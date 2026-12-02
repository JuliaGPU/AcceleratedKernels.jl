const ALLOWED_RAND_SCALARS = Union{
    UInt8, UInt16, UInt32, UInt64,
    Int8, Int16, Int32, Int64,
    Float16, Float32, Float64,
    Bool
}

@inline function _check_rand_eltype(::Type{T}) where {T}
    T <: ALLOWED_RAND_SCALARS ||
        throw(ArgumentError("Unsupported eltype $T. Supported: $(ALLOWED_RAND_SCALARS)"))
end


"""
    AbstractAKRNG

Abstract supertype for AcceleratedKernels RNG objects, such as [`CounterRNG`](@ref) or
[`StreamRNG`](@ref).
"""
abstract type AbstractAKRNG end


# Internal algorithm supertypes: `Philox` is currently the only `CounterRNG` algorithm, and
# `Xoshiro256PP` the only `StreamRNG` algorithm
abstract type CounterRNGAlgorithm end
abstract type StreamRNGAlgorithm end


# Internal supertype for stream states: immutable values, replaced by `StreamRNG` as it advances
abstract type StreamRNGState end


# Internal: build an algorithm's initial stream state from `seed`
@inline function stream_init_state(seed::UInt64, alg::StreamRNGAlgorithm)::StreamRNGState
    throw(ArgumentError("No stream_init_state implementation for RNG algorithm: $(typeof(alg))"))
end


"""
    StreamRNG(
        seed::Integer;
        alg::StreamRNGAlgorithm=Xoshiro256PP(),
        state::Union{Nothing, StreamRNGState}=nothing,
    )

Stateful stream RNG for the CPU backend.

`StreamRNG` stores:
- `seed`
- algorithm (`alg`): `Xoshiro256PP()`, the only (and default) algorithm
- current stream state (`state`), initialised from `seed` via SplitMix64 unless given

Constructors:
- `StreamRNG(seed::Integer; alg::StreamRNGAlgorithm=Xoshiro256PP(), state=nothing)`
  Uses an explicit non-negative seed.
- `StreamRNG(; alg::StreamRNGAlgorithm=Xoshiro256PP(), state=nothing)`
  Auto-seeds once using `Base.rand(UInt64)`.
"""
mutable struct StreamRNG{A <: StreamRNGAlgorithm, S <: StreamRNGState} <: AbstractAKRNG
    const seed::UInt64
    const alg::A
    state::S
end


function StreamRNG(
    seed::Integer;
    alg::StreamRNGAlgorithm=Xoshiro256PP(),
    state::Union{Nothing, StreamRNGState}=nothing,
)
    @argcheck seed >= 0 "Seed must be a non-negative integer"
    seed_u64 = UInt64(seed)
    state_obj = isnothing(state) ? stream_init_state(seed_u64, alg) : state
    return StreamRNG(seed_u64, alg, state_obj)
end


function StreamRNG(;
    alg::StreamRNGAlgorithm=Xoshiro256PP(),
    state::Union{Nothing, StreamRNGState}=nothing,
)
    return StreamRNG(Base.rand(UInt64); alg, state)
end


StreamRNG(seed::Integer, alg::StreamRNGAlgorithm) = StreamRNG(seed; alg)
StreamRNG(seed::Integer, alg::StreamRNGAlgorithm, state::StreamRNGState) =
    StreamRNG(seed; alg, state)


"""
    reset!(rng::StreamRNG)

Reset `rng.state` to the seed-derived initial stream state.
"""
@inline function reset!(rng::StreamRNG)
    rng.state = stream_init_state(rng.seed, rng.alg)
    return rng
end


"""
    CounterRNG(seed::Integer; alg::CounterRNGAlgorithm=Philox())

Counter-based RNG for [`rand!`](@ref).

`CounterRNG` stores:
- `seed`
- algorithm (`alg`)
- stream `offset`

The default algorithm is `Philox()`.

`seed` may be any non-negative `Integer`. It is normalised to `UInt64` internally.
`offset` is initialised to `0` by default and advances by `length(v)` after each [`rand!`](@ref)
call.

Constructors:
- `CounterRNG(seed::Integer; alg::CounterRNGAlgorithm=Philox(), offset::Integer=0)`
  Uses an explicit non-negative seed and offset.
- `CounterRNG(; alg::CounterRNGAlgorithm=Philox(), offset::Integer=0)`
  Auto-seeds once using `Base.rand(UInt64)`, with default `offset == 0`.
"""
mutable struct CounterRNG{A <: CounterRNGAlgorithm} <: AbstractAKRNG
    const seed::UInt64
    const alg::A
    offset::UInt64
end


function CounterRNG(seed::Integer; alg::CounterRNGAlgorithm=Philox(), offset::Integer=0)
    @argcheck seed >= 0 "Seed must be a non-negative integer"
    @argcheck offset >= 0 "Offset must be a non-negative integer"
    CounterRNG(UInt64(seed), alg, UInt64(offset))
end


function CounterRNG(; alg::CounterRNGAlgorithm=Philox(), offset::Integer=0)
    CounterRNG(Base.rand(UInt64); alg, offset)
end


CounterRNG(seed::Integer, alg::CounterRNGAlgorithm) = CounterRNG(seed; alg)


"""
    reset!(rng::CounterRNG)

Reset `rng.offset` to `0x0`.
"""
@inline function reset!(rng::CounterRNG)
    rng.offset = UInt64(0)
    return rng
end




# Shared helpers
include("utilities.jl")

# Algorithm-specific integer generators
include("splitmix.jl")
include("philox.jl")
include("rand_cpu.jl")

# Normally distributed scalar generators and randn!
include("ziggurat.jl")
include("randn.jl")




"""
    rand!(
        [rng::AbstractAKRNG,]
        v::AbstractArray{T};
        backend::Union{Nothing, Backend}=nothing,
        block_size::Int=256,
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,
    )

Fill `v` in-place with pseudo-random values, and return it. The backend is resolved from `v`
unless given; `block_size` applies to kernels and `max_tasks` / `min_elems` to host threads.

- For [`CounterRNG`](@ref), each `v[i]` uses counter `rng.offset + UInt64(i - 1)` in linear
  indexing order, and `rng.offset` advances by `length(v)`. Values depend only on the seed and the
  counter, so they are identical on every backend and for any launch configuration.
- For [`StreamRNG`](@ref) (host backend only), `v[i]` is the `i`th output of the Xoshiro256++
  stream from `rng.state` in linear indexing order, and `rng.state` advances by `length(v)` steps.
  Each value is converted exactly as Base's scalar `rand(::Xoshiro, T)`, so the result equals a
  sequential loop over a `Random.Xoshiro` with the same state, regardless of the number of tasks.
- Without `rng`: a fresh auto-seeded `StreamRNG()` on the host backend. On other backends this
  forwards to the array package's own `Random.rand!(v)` (GPUArrays' RNG for JuliaGPU backends), and
  the keyword settings are unused; pass a `CounterRNG` for values identical across backends.

Supported scalar element types are:
- `UInt8`, `UInt16`, `UInt32`, `UInt64`
- `Int8`, `Int16`, `Int32`, `Int64`
- `Float16`, `Float32`, `Float64`
- `Bool`

Semantics for [`CounterRNG`](@ref):
- Unsigned integers: raw random bit patterns of requested width.
- Signed integers: corresponding unsigned patterns reinterpreted as signed.
- Floats: mantissa-based conversion from `UInt32`/`UInt64` into `[0, 1)`, uniform over the
  produced mantissa grid (not over all representable floats).
- Bool: `true` if the raw `UInt` draw is odd (`isodd(u)`), otherwise `false`.
"""
function rand!(
    rng::AbstractAKRNG,
    v::AbstractArray{T};
    backend::Union{Nothing, Backend}=nothing,
    block_size::Int=256,
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
) where T
    _check_rand_eltype(T)
    backend = resolve_backend(backend, v)

    if rng isa CounterRNG
        crng = rng::CounterRNG

        # Local isbits captures from mutable rng object
        seed, alg, initial_offset = crng.seed, crng.alg, crng.offset

        # One block evaluation per group of elements
        _fill_groups!(
            rand_group, seed, alg, v, initial_offset, _rand_group_size(alg, T),
            backend, block_size, max_tasks, min_elems,
        )

        crng.offset += UInt64(length(v))
        return v
    end

    if rng isa StreamRNG{Xoshiro256PP}
        srng = rng::StreamRNG{Xoshiro256PP}
        @argcheck runs_threads(backend) "StreamRNG is only supported on the host backend"

        _xoshiro_fill_stream!(
            _xoshiro_scalar_from_uint64, srng, v, Val(XOSHIRO_RAND_LANES);
            max_tasks, min_elems,
        )
        return v
    end

    throw(ArgumentError(
        "No rand! implementation for RNG type $(typeof(rng)) on backend $(backend)"
    ))
end


function rand!(
    v::AbstractArray{T};
    backend::Union{Nothing, Backend}=nothing,
    block_size::Int=256,
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
) where T
    _check_rand_eltype(T)
    return _fill_default!(
        rand!, Random.rand!, v, resolve_backend(backend, v);
        block_size, max_tasks, min_elems,
    )
end


"""
    rand(
        [rng::AbstractAKRNG,]
        [::Type{T},]
        dims::Integer...;
        backend::Union{Nothing, Backend}=nothing,
        block_size::Int=256,
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,
    )

Allocate an array of element type `T` and shape `dims` on `backend`, fill it in-place via
[`rand!`](@ref), and return it.

- `backend` omitted: the host backend.
- `rng` omitted: fills via [`rand!`](@ref) without an RNG (a fresh `StreamRNG()` on the host
  backend, the array package's `Random.rand!` otherwise).
- `T` omitted: `Float64` on the host backend, `Float32` otherwise.
"""
function rand(
    rng::AbstractAKRNG,
    ::Type{T},
    dims::Integer...;
    backend::Union{Nothing, Backend}=nothing,
    kwargs...,
) where T
    _check_rand_eltype(T)
    backend = resolve_backend(backend)
    v = KernelAbstractions.allocate(backend, T, Base.map(Int, dims))
    return rand!(rng, v; backend, kwargs...)
end


function rand(
    ::Type{T},
    dims::Integer...;
    backend::Union{Nothing, Backend}=nothing,
    kwargs...,
) where T
    _check_rand_eltype(T)
    backend = resolve_backend(backend)
    v = KernelAbstractions.allocate(backend, T, Base.map(Int, dims))
    return rand!(v; backend, kwargs...)
end


function rand(
    rng::AbstractAKRNG,
    dims::Integer...;
    backend::Union{Nothing, Backend}=nothing,
    kwargs...,
)
    backend = resolve_backend(backend)
    return rand(rng, _default_rand_eltype(backend), dims...; backend, kwargs...)
end


function rand(dims::Integer...; backend::Union{Nothing, Backend}=nothing, kwargs...)
    backend = resolve_backend(backend)
    return rand(_default_rand_eltype(backend), dims...; backend, kwargs...)
end


rand(; kwargs...) = throw(ArgumentError("rand requires at least one dimension"))
