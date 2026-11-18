const ALLOWED_RANDN_SCALARS = Union{
    Float16, Float32, Float64
}

@inline function randn_pair(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    pair_counter::UInt64,
    ::Type{Float16},
)::Tuple{Float16, Float16}
    z0, z1 = randn_pair(seed, alg, pair_counter, Float32)
    return Float16(z0), Float16(z1)
end


# Box-Muller transform from raw random bits: `u_radius` sets the radius, `u_angle` the angle.
# `sqrt_llvm` skips the DomainError branch of `sqrt`; the argument is always non-negative here.
@inline function _box_muller(
    ::Type{T},
    u_radius::UIntType,
    u_angle::UIntType,
)::Tuple{T, T} where {T <: Union{Float32, Float64}, UIntType <: Union{UInt32, UInt64}}
    radius = Base.sqrt_llvm(T(-2) * _fast_log(T, u_radius))
    stheta, ctheta = _fast_sincospi(T, u_angle)
    return radius * ctheta, radius * stheta
end


# One UInt64 draw per pair: the two 32-bit halves drive the radius and angle respectively
@inline function randn_pair(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    pair_counter::UInt64,
    ::Type{Float32},
)::Tuple{Float32, Float32}
    u = rand_uint(seed, alg, pair_counter, UInt64)
    return _box_muller(Float32, _u32_lo(u), _u32_hi(u))
end


# Two UInt64 draws per pair, at counters `2 * pair_counter` (radius) and `2 * pair_counter + 1` (angle)
@inline function randn_pair(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    pair_counter::UInt64,
    ::Type{Float64},
)::Tuple{Float64, Float64}
    c0 = pair_counter << 1
    u_radius = rand_uint(seed, alg, c0, UInt64)
    u_angle = rand_uint(seed, alg, c0 + UInt64(1), UInt64)
    return _box_muller(Float64, u_radius, u_angle)
end


@inline function randn_pair(::UInt64, ::CounterRNGAlgorithm, ::UInt64, ::Type{T}) where {T}
    throw(ArgumentError(
        "Unsupported normal random type $(T). Supported: $(ALLOWED_RANDN_SCALARS)"
    ))
end


@inline function randn_scalar(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    normal_counter::UInt64,
    ::Type{T},
)::T where {T <: ALLOWED_RANDN_SCALARS}
    pair_counter = normal_counter >> 1
    z0, z1 = randn_pair(seed, alg, pair_counter, T)
    return iszero(normal_counter & UInt64(0x1)) ? z0 : z1
end


@inline function randn_scalar(::UInt64, ::CounterRNGAlgorithm, ::UInt64, ::Type{T}) where {T}
    throw(ArgumentError(
        "Unsupported normal random scalar type $(T). Supported: $(ALLOWED_RANDN_SCALARS)"
    ))
end


# `Val{ODD}` keeps offset parity in the type domain so each specialization (`ODD==0` / `ODD==1`)
# can fold index bias and head handling at compile time.
# - `Val{0}` => pair `i` writes at indices `(2i-1, 2i)` so bias is `-1`
# - `Val{1}` => pair `i` writes at indices `(2i-2, 2i-1)` so bias is `-2`
@inline _randn_i0_bias(::Val{0}) = -1
@inline _randn_i0_bias(::Val{1}) = -2


# Only the first pair at an odd offset has a `z0` that falls before `v[1]`
@inline _randn_head_in_bounds(::Val{0}, i0) = true
@inline _randn_head_in_bounds(::Val{1}, i0) = i0 >= 1


#=
Fill `v` from the Box-Muller pairs overlapping the normal counters
`[initial_offset, initial_offset + length(v))`, with one task/thread per pair.

When the offset or end is odd, the first or last pair straddles the array bounds; the out-of-bounds
half is computed and discarded, so `v[i]` depends only on its counter `initial_offset + i - 1`.
This keeps head and tail handling inside the single parallel launch (no scalar writes).
=#
@inline function _randn_core!(
    v::AbstractArray{T}, seed, alg, initial_offset,
    backend, max_tasks, min_elems, prefer_threads, block_size,
    ::Val{ODD},
) where {T, ODD}

    len = length(v)

    # Pairs covering counters `[initial_offset, initial_offset + len)`
    pair_start = initial_offset >> 1
    pair_count = (len + ODD + 1) >> 1

    # Capture `Val(ODD)` into the closure so parity handling stays compile-time inside the loop.
    odd_val = Val(ODD)

    foreachindex(
        Base.OneTo(pair_count), backend;
        max_tasks, min_elems, prefer_threads, block_size,
    ) do i
        pair_counter = pair_start + _counter_from_index(i)
        z0, z1 = randn_pair(seed, alg, pair_counter, T)
        i0 = (i << 1) + _randn_i0_bias(odd_val)

        if 1 < i < pair_count
            # Interior pairs always lie fully inside `v`; unconditional stores can be merged
            @inbounds v[i0] = z0
            @inbounds v[i0 + 1] = z1
        else
            # Boundary pairs may straddle either end of `v`
            _randn_head_in_bounds(odd_val, i0) && (@inbounds v[i0] = z0)
            i0 + 1 <= len && (@inbounds v[i0 + 1] = z1)
        end
    end

    return v
end


"""
    randn!(
        rng::CounterRNG,
        v::AbstractArray{T},
        backend::Backend=get_backend(v);

        # CPU settings
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,
        prefer_threads::Bool=true,

        # GPU settings
        block_size::Int=256,
    ) where {T <: AbstractFloat}

Fill `v` in-place with pseudo-random samples from a standard normal distribution.

For `v[i]`, the normal stream counter is `rng.offset + UInt64(i - 1)` in linear indexing order.
Values are generated using Box-Muller, with polynomial `log` and `sincospi` evaluated directly on
the raw random bits in the requested precision (`Float16` is computed in `Float32`).

After filling `v`, `rng.offset` advances by `length(v)`.

It can be called without an `rng`, in which case the default `CounterRNG` will be used.
"""
function randn!(
    rng::CounterRNG,
    v::AbstractArray{T},
    backend::Backend=get_backend(v);

    # CPU settings
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
    prefer_threads::Bool=true,

    # GPU settings
    block_size::Int=256,
) where T

    @argcheck T <: ALLOWED_RANDN_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RANDN_SCALARS)"

    isempty(v) && return v

    # Local isbits captures from mutable rng object.
    seed, alg, initial_offset = rng.seed, rng.alg, rng.offset

    core_args = (
        v, seed, alg, initial_offset, backend, max_tasks, min_elems, prefer_threads, block_size
    )

    # Dispatch depending on required initial index bias
    if iseven(initial_offset)
        _randn_core!(core_args..., Val(0))
    else
        _randn_core!(core_args..., Val(1))
    end

    rng.offset += UInt64(length(v))

    v
end


randn!(v::AbstractArray, args...; kwargs...) = randn!(CounterRNG(), v, args...; kwargs...)


"""
    randn(
        rng::CounterRNG,
        backend::Backend,
        ::Type{T},
        dims::Integer...;

        # CPU settings
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,
        prefer_threads::Bool=true,

        # GPU settings
        block_size::Int=256,
    ) where T

Allocate an array of element type `T` on `backend` with shape `dims`, fill it in-place via
[`randn!`](@ref), and return it.

Convenience overloads:
- `rng` omitted: uses a fresh `CounterRNG()`.
- `backend` omitted: defaults to `CPU_BACKEND`.
- `T` omitted: defaults by backend (`Float64` on CPU backend, `Float32` otherwise).
"""
function randn(
    rng::CounterRNG,
    backend::Backend,
    ::Type{T},
    dims::Integer...;

    # CPU settings
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
    prefer_threads::Bool=true,

    # GPU settings
    block_size::Int=256,
) where T
    @argcheck T <: ALLOWED_RANDN_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RANDN_SCALARS)"
    return _allocate_and_fill_rand(
        randn!, rng, backend, T, dims...;
        max_tasks, min_elems, prefer_threads, block_size,
    )
end


function randn(rng::CounterRNG, backend::Backend, dims::Integer...; kwargs...)
    DefaultScalarType = (backend == CPU_BACKEND) ? Float64 : Float32
    randn(rng, backend, DefaultScalarType, dims...; kwargs...)
end


randn(rng::CounterRNG, args...; kwargs...) = randn(rng, CPU_BACKEND, args...; kwargs...)
randn(backend::Backend, args...; kwargs...) = randn(CounterRNG(), backend, args...; kwargs...)
randn(::Type{T}, dims::Integer...; kwargs...) where {T} = randn(CPU_BACKEND, T, dims...; kwargs...)
randn(dims::Integer...; kwargs...) = randn(CPU_BACKEND, dims...; kwargs...)
randn(; kwargs...) = throw(ArgumentError("randn requires at least one dimension"))
