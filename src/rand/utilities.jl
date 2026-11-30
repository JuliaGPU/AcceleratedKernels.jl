# lo: rightmost 32 bits, hi: leftmost 32 bits
@inline _u32_lo(x::UInt64)::UInt32 = UInt32(x & UInt64(0xffffffff))
@inline _u32_hi(x::UInt64)::UInt32 = UInt32(x >> 32)

# Construct UInt64 by bit concatenation of two UInt32s
@inline _u64_from_u32s(lo::UInt32, hi::UInt32)::UInt64 = (UInt64(hi) << 32) | UInt64(lo)

# Get counter used for CounterRNG from element index
@inline _counter_from_index(i)::UInt64 = UInt64(i - one(i))


#=
Fill `v` without an explicit RNG. On the CPU backend this uses a fresh auto-seeded `StreamRNG` with
AK's parallel fill. On other backends it forwards to the array package's own `Random` implementation
(e.g. GPUArrays' Philox RNG for CUDA and Metal arrays), so AK does not duplicate the GPU `Random`
front end; AK's keyword settings do not apply there. Pass an explicit `CounterRNG` for fills that
are identical across backends.
=#
@inline function _fill_default!(
    ak_fill!,
    random_fill!,
    v::AbstractArray,
    backend::Backend;
    max_tasks::Int,
    min_elems::Int,
    prefer_threads::Bool,
    block_size::Int,
)
    if backend == CPU_BACKEND
        return ak_fill!(StreamRNG(), v, backend; max_tasks, min_elems, prefer_threads, block_size)
    else
        random_fill!(v)
        return v
    end
end


# Shared allocation + fill helper for rand/randn convenience constructors.
@inline function _allocate_and_fill_rand(
    fill!,
    rng::AbstractAKRNG,
    backend::Backend,
    ::Type{T},
    dims::Integer...;

    # CPU settings
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
    prefer_threads::Bool=true,

    # GPU settings
    block_size::Int=256,
) where {T}
    dims_int = Base.map(Int, dims)
    v = KernelAbstractions.allocate(backend, T, dims_int)
    fill!(rng, v, backend; max_tasks, min_elems, prefer_threads, block_size)
    return v
end


#=
Fill `v` from groups of `G` consecutive outputs (e.g. one Philox block, or one Box-Muller pair),
with one task/thread per group overlapping the counters `[initial_offset, initial_offset + length(v))`.
`group_fn(seed, alg, g, T)` (e.g. `rand_group` or `randn_group`) returns the `G` outputs for counters
`g * G` to `g * G + G - 1`. It is called directly rather than through a captured closure, which ran
~1.5x slower on CPU.

When the offset or end is not a multiple of `G`, the first or last group straddles the array bounds;
its out-of-bounds outputs are computed and discarded, so `v[i]` depends only on its counter
`initial_offset + i - 1`. This keeps head and tail handling inside the single parallel launch.
=#
@inline function _fill_groups!(
    group_fn::F,
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    v::AbstractArray{T},
    initial_offset::UInt64,
    ::Val{G},
    backend::Backend,
    max_tasks::Int,
    min_elems::Int,
    prefer_threads::Bool,
    block_size::Int,
) where {F, T, G}

    len = length(v)
    iszero(len) && return v

    # Position of v[1] within its group, and the groups covering all of v
    head = Int(initial_offset % UInt64(G))
    group_start = initial_offset ÷ UInt64(G)
    group_count = cld(len + head, G)

    foreachindex(
        Base.OneTo(group_count), backend;
        max_tasks, min_elems, prefer_threads, block_size,
    ) do i
        outs = group_fn(seed, alg, group_start + _counter_from_index(i), T)
        i0 = (i - 1) * G + 1 - head

        if 1 < i < group_count
            # Interior groups always lie fully inside `v`; unconditional stores can be merged
            for k in 1:G
                @inbounds v[i0 + k - 1] = outs[k]
            end
        else
            # Boundary groups may straddle either end of `v`
            for k in 1:G
                j = i0 + k - 1
                1 <= j <= len && (@inbounds v[j] = outs[k])
            end
        end
    end

    return v
end




@inline _rand_scalar_uint_type(::Type{UInt8}) = UInt32
@inline _rand_scalar_uint_type(::Type{UInt16}) = UInt32
@inline _rand_scalar_uint_type(::Type{UInt32}) = UInt32
@inline _rand_scalar_uint_type(::Type{Int8}) = UInt32
@inline _rand_scalar_uint_type(::Type{Int16}) = UInt32
@inline _rand_scalar_uint_type(::Type{Int32}) = UInt32
@inline _rand_scalar_uint_type(::Type{Float16}) = UInt32
@inline _rand_scalar_uint_type(::Type{Float32}) = UInt32
@inline _rand_scalar_uint_type(::Type{UInt64}) = UInt64
@inline _rand_scalar_uint_type(::Type{Int64}) = UInt64
@inline _rand_scalar_uint_type(::Type{Float64}) = UInt64
@inline _rand_scalar_uint_type(::Type{Bool}) = UInt32


@inline _rand_scalar_from_uint(::Type{UInt8}, u::UInt32)::UInt8 = trunc(UInt8, u >> 24)
@inline _rand_scalar_from_uint(::Type{UInt16}, u::UInt32)::UInt16 = trunc(UInt16, u >> 16)
@inline _rand_scalar_from_uint(::Type{UInt32}, u::UInt32)::UInt32 = u
@inline _rand_scalar_from_uint(::Type{UInt64}, u::UInt64)::UInt64 = u
@inline _rand_scalar_from_uint(::Type{Int8}, u::UInt32)::Int8 = reinterpret(Int8, trunc(UInt8, u >> 24))
@inline _rand_scalar_from_uint(::Type{Int16}, u::UInt32)::Int16 = reinterpret(Int16, trunc(UInt16, u >> 16))
@inline _rand_scalar_from_uint(::Type{Int32}, u::UInt32)::Int32 = reinterpret(Int32, u)
@inline _rand_scalar_from_uint(::Type{Int64}, u::UInt64)::Int64 = reinterpret(Int64, u)
@inline _rand_scalar_from_uint(::Type{Float16}, u::UInt32)::Float16 = uint32_to_unit_float16(u)
@inline _rand_scalar_from_uint(::Type{Float32}, u::UInt32)::Float32 = uint32_to_unit_float32(u)
@inline _rand_scalar_from_uint(::Type{Float64}, u::UInt64)::Float64 = uint64_to_unit_float64(u)
@inline _rand_scalar_from_uint(::Type{Bool}, u::UInt32)::Bool = isodd(u)


#=
Internal interface: each counter RNG algorithm implements
`rand_uint(seed::UInt64, alg, counter::UInt64, ::Type{UInt32 / UInt64})`, deterministically mapping
`(seed, alg, counter)` to raw random bits; type conversion is handled separately by `rand_scalar`.
This is the fallback for unsupported algorithms.
=#
@inline function rand_uint(
    ::UInt64,
    alg::CounterRNGAlgorithm,
    ::UInt64,
    ::Type{UIntType}
)::UIntType where {UIntType <: Union{UInt32, UInt64}}
    throw(ArgumentError("No rand_uint implementation for RNG algorithm: $(typeof(alg))"))
end


#=
Shared scalar generation:
1) map requested scalar type to corresponding raw UInt width
2) fill the UInt with random bits
3) convert bits into requested scalar representation
=#
@inline function rand_scalar(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    counter::UInt64,
    ::Type{T}
)::T where {T <: ALLOWED_RAND_SCALARS}

    UIntType = _rand_scalar_uint_type(T)
    u = rand_uint(seed, alg, counter, UIntType)

    return _rand_scalar_from_uint(T, u)
end


@inline function rand_scalar(::UInt64, ::CounterRNGAlgorithm, ::UInt64, ::Type{T}) where {T}
    throw(ArgumentError(
        "Unsupported random scalar type $(T). Supported: $(ALLOWED_RAND_SCALARS)"
    ))
end


# Convert random UInt32 bits to Float16 in [0, 1) by mantissa construction.
@inline function uint32_to_unit_float16(u::UInt32)::Float16

    # Keep 10 random bits for the mantissa (drop 22 rightmost bits from the UInt32)
    # and combine with the bit pattern of Float16(1.0) (sign=0, exponent=15).
    bits = UInt16(0x3c00) | UInt16(u >> 22)

    # Interpret as 1.mantissa, then subtract 1 for [0, 1)
    reinterpret(Float16, bits) - Float16(1)
end


# Convert random UInt32 bits to Float32 in [0, 1) by mantissa construction.
@inline function uint32_to_unit_float32(u::UInt32)::Float32

    # Keep 23 random bits for the mantissa (drop 9 rightmost bits from the UInt32)
    # and combine with the bit pattern of 1.0f0 (sign=0, exponent=127).
    bits = UInt32(0x3f800000) | (u >> 9)

    # Interpret as 1.mantissa, then subtract 1 for [0, 1)
    reinterpret(Float32, bits) - 1.0f0
end


# Convert random UInt64 bits to Float64 in [0, 1) by mantissa construction.
@inline function uint64_to_unit_float64(u::UInt64)::Float64

    # Keep 52 random bits for the mantissa (drop 12 rightmost bits from the UInt64)
    # and combine with the bit pattern of 1.0 (sign=0, exponent=1023).
    bits = UInt64(0x3ff0000000000000) | (u >> 12)

    # Interpret as 1.mantissa, then subtract 1 for [0, 1)
    reinterpret(Float64, bits) - 1.0
end
