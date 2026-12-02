struct Xoshiro256PP <: StreamRNGAlgorithm end


# Xoshiro256++ state: four 64-bit words, replaced (not mutated) as the stream advances
struct XoshiroState <: StreamRNGState
    s0::UInt64
    s1::UInt64
    s2::UInt64
    s3::UInt64
end


# Jump-ahead table dimensions
const XOSHIRO_STATE_BITS = 256
const XOSHIRO_JUMP_BITS = 64

# Below this many elements per task, spawning and jumping costs more than it saves. Results do not
# depend on the task count, so raising the user's `min_elems` to this floor is purely a speed
# choice.
const XOSHIRO_MIN_ELEMS_PER_TASK = 8192

# Within a task, the number of stream segments advanced in lockstep (tuned separately for uniform
# and normal output), and the shortest range worth splitting into lanes (each extra lane costs a
# jump)
const XOSHIRO_RAND_LANES = 4
const XOSHIRO_RANDN_LANES = 2
const XOSHIRO_MIN_ELEMS_LANES = 256


# Seed the four state words with consecutive SplitMix64 outputs
@inline function stream_init_state(seed::UInt64, ::Xoshiro256PP)::XoshiroState
    s0 = _splitmix64_mix(seed + 1 * SPLITMIX64_INCREMENT)
    s1 = _splitmix64_mix(seed + 2 * SPLITMIX64_INCREMENT)
    s2 = _splitmix64_mix(seed + 3 * SPLITMIX64_INCREMENT)
    s3 = _splitmix64_mix(seed + 4 * SPLITMIX64_INCREMENT)
    return XoshiroState(s0, s1, s2, s3)
end


# One Xoshiro256++ step: return the output of the current state, and the next state
@inline function _xoshiro_next(st::XoshiroState)::Tuple{UInt64, XoshiroState}
    s0, s1, s2, s3 = st.s0, st.s1, st.s2, st.s3
    out = bitrotate(s0 + s3, 23) + s0

    t = s1 << 17
    s2 = xor(s2, s0)
    s3 = xor(s3, s1)
    s1 = xor(s1, s2)
    s0 = xor(s0, s3)
    s2 = xor(s2, t)
    s3 = bitrotate(s3, 45)

    return out, XoshiroState(s0, s1, s2, s3)
end


#=
Convert one raw Xoshiro output to the requested scalar exactly as Base's scalar
`rand(::Xoshiro, T)` does, so a stream fill matches a scalar loop over `Random.Xoshiro`:
- narrower integers and Bool take the leftmost bits
- floats scale the leftmost bits of the matching unsigned width onto a grid in [0, 1)
=#
@inline _xoshiro_scalar_from_uint64(::Type{UInt64}, u::UInt64)::UInt64 = u
@inline _xoshiro_scalar_from_uint64(::Type{Int64}, u::UInt64)::Int64 = u % Int64
@inline function _xoshiro_scalar_from_uint64(
    ::Type{T},
    u::UInt64,
)::T where {T <: Union{Bool, UInt8, UInt16, UInt32, Int8, Int16, Int32}}
    return (u >>> (64 - 8 * sizeof(T))) % T
end
@inline function _xoshiro_scalar_from_uint64(::Type{Float16}, u::UInt64)::Float16
    return Float16(Float32(u >>> 53) * Float32(0x1.0p-11))
end
@inline function _xoshiro_scalar_from_uint64(::Type{Float32}, u::UInt64)::Float32
    return Float32(u >>> 40) * Float32(0x1.0p-24)
end
@inline function _xoshiro_scalar_from_uint64(::Type{Float64}, u::UInt64)::Float64
    return Float64(u >>> 11) * 0x1.0p-53
end


#=
Jump-ahead. One Xoshiro step is linear over GF(2), so stepping `2^k` times is a fixed 256x256
bit-matrix. `XOSHIRO_JUMP_MAPS[:, k + 1]` stores the columns of that matrix for `2^k` steps,
with column `j` being the image of the state with only bit `j` set.

Advancing by `n` steps applies the matrix for each set bit of `n`, i.e. at most 64 matrix-vector
products regardless of `n`.
=#
@inline function _xoshiro_basis_state(bit::Int)::XoshiroState
    word = UInt64(1) << (bit % 64)
    return XoshiroState(
        bit < 64 ? word : UInt64(0),
        64 <= bit < 128 ? word : UInt64(0),
        128 <= bit < 192 ? word : UInt64(0),
        192 <= bit ? word : UInt64(0),
    )
end


# XOR into `acc` the matrix columns selected by the set bits of one state word
@inline function _xoshiro_accumulate_word(
    acc::XoshiroState,
    maps::Matrix{XoshiroState},
    k::Int,
    w::UInt64,
    bit_offset::Int,
)::XoshiroState
    s0, s1, s2, s3 = acc.s0, acc.s1, acc.s2, acc.s3
    while w != 0
        col = @inbounds maps[bit_offset + trailing_zeros(w) + 1, k]
        s0 = xor(s0, col.s0)
        s1 = xor(s1, col.s1)
        s2 = xor(s2, col.s2)
        s3 = xor(s3, col.s3)
        w &= w - UInt64(1)
    end
    return XoshiroState(s0, s1, s2, s3)
end


# Apply the `k`th matrix in `maps` to `st`
@inline function _xoshiro_apply_map(
    maps::Matrix{XoshiroState},
    k::Int,
    st::XoshiroState,
)::XoshiroState
    acc = XoshiroState(UInt64(0), UInt64(0), UInt64(0), UInt64(0))
    acc = _xoshiro_accumulate_word(acc, maps, k, st.s0, 0)
    acc = _xoshiro_accumulate_word(acc, maps, k, st.s1, 64)
    acc = _xoshiro_accumulate_word(acc, maps, k, st.s2, 128)
    acc = _xoshiro_accumulate_word(acc, maps, k, st.s3, 192)
    return acc
end


function _xoshiro_build_jump_maps()::Matrix{XoshiroState}
    maps = Matrix{XoshiroState}(undef, XOSHIRO_STATE_BITS, XOSHIRO_JUMP_BITS)

    # 2^0 steps: image of each basis state under a single step
    for bit in 0:(XOSHIRO_STATE_BITS - 1)
        _, maps[bit + 1, 1] = _xoshiro_next(_xoshiro_basis_state(bit))
    end

    # 2^k steps: square the 2^(k-1) matrix by applying it to each of its own columns
    for k in 2:XOSHIRO_JUMP_BITS, j in 1:XOSHIRO_STATE_BITS
        maps[j, k] = _xoshiro_apply_map(maps, k - 1, maps[j, k - 1])
    end

    return maps
end


const XOSHIRO_JUMP_MAPS = _xoshiro_build_jump_maps()


# Advance `st` by `n` steps in bounded time
@inline function _xoshiro_jump(st::XoshiroState, n::UInt64)::XoshiroState
    k = 1
    while n != 0
        if isodd(n)
            st = _xoshiro_apply_map(XOSHIRO_JUMP_MAPS, k, st)
        end
        n >>= 1
        k += 1
    end
    return st
end


# Fill `v[idx[i]] = f(T, u_i)` for `i` in `irange` sequentially from `st`, where `u_i` is the stream
# output at position `i`; return the state after the last step
@inline function _xoshiro_fill_sequential!(
    f,
    v::AbstractArray{T},
    idx,
    irange::UnitRange{Int},
    st::XoshiroState,
)::XoshiroState where {T}
    @inbounds for i in irange
        u, st = _xoshiro_next(st)
        v[idx[i]] = f(T, u)
    end
    return st
end


#=
Same result as `_xoshiro_fill_sequential!`, but faster: `irange` is split into `K` contiguous
segments of the same stream, each lane jumps to its segment start, and all lanes advance in
lockstep (independent dependency chains, as in Base's bulk Xoshiro fill). Any remainder after the
`K` equal segments continues from the last lane, so the returned state is the same as sequential.

Kept out of line as a function barrier: inlined into the task closure, the ziggurat kernel ran ~30%
slower.
=#
@noinline function _xoshiro_fill_lanes!(
    f,
    v::AbstractArray{T},
    idx,
    irange::UnitRange{Int},
    st::XoshiroState,
    ::Val{K},
)::XoshiroState where {T, K}
    seg_len = length(irange) ÷ K
    i0 = first(irange)

    lanes = ntuple(k -> _xoshiro_jump(st, UInt64((k - 1) * seg_len)), Val(K))

    @inbounds for r in 0:(seg_len - 1)
        steps = Base.map(_xoshiro_next, lanes)
        lanes = Base.map(last, steps)
        for k in 1:K
            v[idx[i0 + (k - 1) * seg_len + r]] = f(T, first(steps[k]))
        end
    end

    return _xoshiro_fill_sequential!(f, v, idx, (i0 + K * seg_len):last(irange), lanes[K])
end


# Fill `v[idx[i]]` for `i` in `irange` from `st`, using `K` lanes when the range is long enough
@inline function _xoshiro_fill_range!(
    f,
    v::AbstractArray,
    idx,
    irange::UnitRange{Int},
    st::XoshiroState,
    lanes::Val{K},
)::XoshiroState where {K}
    if K > 1 && length(irange) >= XOSHIRO_MIN_ELEMS_LANES
        return _xoshiro_fill_lanes!(f, v, idx, irange, st, lanes)
    else
        return _xoshiro_fill_sequential!(f, v, idx, irange, st)
    end
end


#=
Parallel Xoshiro256++ stream fill, shared by `rand!` and `randn!`.

`v[i]` (in linear indexing order) is `f(T, u_i)`, where `u_i` is the `i`th output from `rng.state`;
`f` must consume exactly that one output. Each task jumps directly to the stream position of its
first element, so the result is identical for any number of tasks. The task holding the last
element finishes exactly `length(v)` steps ahead, giving the new state.
=#
function _xoshiro_fill_stream!(
    f::F,
    rng::StreamRNG{Xoshiro256PP},
    v::AbstractArray,
    lanes::Val;
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
) where {F}

    num_elems = length(v)
    iszero(num_elems) && return v

    idx = eachindex(IndexLinear(), v)
    start_state = rng.state
    end_state = Ref(start_state)

    min_elems = max(min_elems, XOSHIRO_MIN_ELEMS_PER_TASK)
    itask_partition(num_elems, max_tasks, min_elems) do _, irange
        st = _xoshiro_jump(start_state, UInt64(first(irange) - 1))
        st = _xoshiro_fill_range!(f, v, idx, irange, st, lanes)
        last(irange) == num_elems && (end_state[] = st)
    end

    rng.state = end_state[]
    return v
end
