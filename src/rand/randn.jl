const ALLOWED_RANDN_SCALARS = Union{
    Float16, Float32, Float64
}

@inline function _check_randn_eltype(::Type{T}) where {T}
    T <: ALLOWED_RANDN_SCALARS ||
        throw(ArgumentError("Unsupported eltype $T. Supported: $(ALLOWED_RANDN_SCALARS)"))
end


#=
Key domains: normal samples draw from their own independent streams, one per precision, by mixing a
constant into the seed. The counter layouts differ (one counter per uniform in `rand!`, one per
Float32 pair, two per Float64 pair), so without this, a mixed sequence of calls sharing one
`CounterRNG` could make two different elements read the same random word. Constants are SHA-512
initial hash values (nothing up the sleeve).
=#
const RANDN_DOMAIN_F32 = 0x3c6ef372fe94f82b
const RANDN_DOMAIN_F64 = 0xa54ff53a5f1d36f1

@inline function randn_pair(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    pair_counter::UInt64,
    ::Type{Float16},
)::Tuple{Float16, Float16}
    z0, z1 = randn_pair(seed, alg, pair_counter, Float32)
    return Float16(z0), Float16(z1)
end


#=
Box-Muller via PhiloxRNG.jl's `boxmuller(F, u1, u2)`, which uses fast polynomial `log` and
`sincospi` evaluated directly on the raw bits in the output precision (no libm calls and no Float64
widening): `u1` sets the angle and `u2` the radius. Pairs below take `(u1, u2)` from consecutive
draws, so for `Philox` they are exactly PhiloxRNG's `randn_f32` / `randn_f64` outputs.
=#

# One UInt64 draw per pair, split into its two 32-bit halves
@inline function randn_pair(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    pair_counter::UInt64,
    ::Type{Float32},
)::Tuple{Float32, Float32}
    u = rand_uint(xor(seed, RANDN_DOMAIN_F32), alg, pair_counter, UInt64)
    return PhiloxRNG.boxmuller(Float32, _u32_lo(u), _u32_hi(u))
end


# Two UInt64 draws per pair, at counters `2 * pair_counter` and `2 * pair_counter + 1`
@inline function randn_pair(
    seed::UInt64,
    alg::CounterRNGAlgorithm,
    pair_counter::UInt64,
    ::Type{Float64},
)::Tuple{Float64, Float64}
    domain_seed = xor(seed, RANDN_DOMAIN_F64)
    c0 = pair_counter << 1
    u1 = rand_uint(domain_seed, alg, c0, UInt64)
    u2 = rand_uint(domain_seed, alg, c0 + UInt64(1), UInt64)
    return PhiloxRNG.boxmuller(Float64, u1, u2)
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


# Outputs per group in `randn!`: one Box-Muller pair by default
@inline _randn_group_size(::CounterRNGAlgorithm, ::Type) = Val(2)
@inline randn_group(seed::UInt64, alg::CounterRNGAlgorithm, group::UInt64, ::Type{T}) where {T} =
    randn_pair(seed, alg, group, T)


# Philox: a Float64 pair is exactly one block; same values as the generic method, which reads the
# block's two 64-bit halves through `rand_uint` at counters `2p` and `2p + 1`
@inline function randn_pair(
    seed::UInt64,
    alg::Philox,
    pair_counter::UInt64,
    ::Type{Float64},
)::Tuple{Float64, Float64}
    return PhiloxRNG.randn_f64(pair_counter, UInt64(0), xor(seed, RANDN_DOMAIN_F64))
end


# Philox: one block holds two Float32 pairs, so fill four outputs per block evaluation
@inline _randn_group_size(::Philox, ::Type{T}) where {T <: Union{Float16, Float32}} = Val(4)
@inline function randn_group(
    seed::UInt64,
    alg::Philox,
    group::UInt64,
    ::Type{Float32},
)::NTuple{4, Float32}
    return PhiloxRNG.randn_f32(group, UInt64(0), xor(seed, RANDN_DOMAIN_F32))
end
@inline function randn_group(
    seed::UInt64,
    alg::Philox,
    group::UInt64,
    ::Type{Float16},
)::NTuple{4, Float16}
    return Base.map(Float16, randn_group(seed, alg, group, Float32))
end


"""
    randn!(
        [rng::AbstractAKRNG,]
        v::AbstractArray{T};
        backend::Union{Nothing, Backend}=nothing,
        block_size::Int=256,
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,
    ) where {T <: AbstractFloat}

Fill `v` in-place with pseudo-random samples from a standard normal distribution, and return it.
The backend is resolved from `v` unless given; `block_size` applies to kernels and `max_tasks` /
`min_elems` to host threads.

- For [`CounterRNG`](@ref), the normal counter of `v[i]` is `rng.offset + UInt64(i - 1)` in linear
  indexing order, and `rng.offset` advances by `length(v)`. Values are generated with Box-Muller
  from PhiloxRNG.jl, with polynomial `log` and `sincospi` evaluated directly on the raw random bits
  in the requested precision (`Float16` is computed in `Float32`).
- For [`StreamRNG`](@ref) (host backend only), `v[i]` is computed by the ziggurat method from the
  `i`th output of the Xoshiro256++ stream from `rng.state`, which advances by `length(v)` steps.
  Each sample consumes exactly one stream output, so the result is identical for any number of
  tasks. `Float16` and `Float32` samples are rounded from `Float64`.
- Without `rng`: a fresh auto-seeded `StreamRNG()` on the host backend. On other backends this
  forwards to the array package's own `Random.randn!(v)` (GPUArrays' RNG for JuliaGPU backends),
  with the keyword settings unused; pass a `CounterRNG` for values identical across backends.

In each case, consecutive fills match one fill of the combined length.
"""
function randn!(
    rng::CounterRNG,
    v::AbstractArray{T};
    backend::Union{Nothing, Backend}=nothing,
    block_size::Int=256,
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
) where T
    _check_randn_eltype(T)
    backend = resolve_backend(backend, v)

    isempty(v) && return v

    # Local isbits captures from mutable rng object.
    seed, alg, initial_offset = rng.seed, rng.alg, rng.offset

    _fill_groups!(
        randn_group, seed, alg, v, initial_offset, _randn_group_size(alg, T),
        backend, block_size, max_tasks, min_elems,
    )

    rng.offset += UInt64(length(v))

    v
end


function randn!(
    rng::StreamRNG{Xoshiro256PP},
    v::AbstractArray{T};
    backend::Union{Nothing, Backend}=nothing,
    block_size::Int=256,
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
) where T
    _check_randn_eltype(T)
    backend = resolve_backend(backend, v)
    @argcheck runs_threads(backend) "StreamRNG is only supported on the host backend"

    return _xoshiro_fill_stream!(
        _ziggurat_normal_from_uint64, rng, v, Val(XOSHIRO_RANDN_LANES);
        max_tasks, min_elems,
    )
end


function randn!(
    v::AbstractArray{T};
    backend::Union{Nothing, Backend}=nothing,
    block_size::Int=256,
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
) where T
    _check_randn_eltype(T)
    return _fill_default!(
        randn!, Random.randn!, v, resolve_backend(backend, v);
        block_size, max_tasks, min_elems,
    )
end


"""
    randn(
        [rng::AbstractAKRNG,]
        [::Type{T},]
        dims::Integer...;
        backend::Union{Nothing, Backend}=nothing,
        block_size::Int=256,
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,
    )

Allocate an array of element type `T` and shape `dims` on `backend`, fill it in-place via
[`randn!`](@ref), and return it.

- `backend` omitted: the host backend.
- `rng` omitted: fills via [`randn!`](@ref) without an RNG (a fresh `StreamRNG()` on the host
  backend, the array package's `Random.randn!` otherwise).
- `T` omitted: `Float64` on the host backend, `Float32` otherwise.
"""
function randn(
    rng::AbstractAKRNG,
    ::Type{T},
    dims::Integer...;
    backend::Union{Nothing, Backend}=nothing,
    kwargs...,
) where T
    _check_randn_eltype(T)
    backend = resolve_backend(backend)
    v = KernelAbstractions.allocate(backend, T, Base.map(Int, dims))
    return randn!(rng, v; backend, kwargs...)
end


function randn(
    ::Type{T},
    dims::Integer...;
    backend::Union{Nothing, Backend}=nothing,
    kwargs...,
) where T
    _check_randn_eltype(T)
    backend = resolve_backend(backend)
    v = KernelAbstractions.allocate(backend, T, Base.map(Int, dims))
    return randn!(v; backend, kwargs...)
end


function randn(
    rng::AbstractAKRNG,
    dims::Integer...;
    backend::Union{Nothing, Backend}=nothing,
    kwargs...,
)
    backend = resolve_backend(backend)
    return randn(rng, _default_rand_eltype(backend), dims...; backend, kwargs...)
end


function randn(dims::Integer...; backend::Union{Nothing, Backend}=nothing, kwargs...)
    backend = resolve_backend(backend)
    return randn(_default_rand_eltype(backend), dims...; backend, kwargs...)
end


randn(; kwargs...) = throw(ArgumentError("randn requires at least one dimension"))
