const ALLOWED_RAND_SCALARS = Union{
    UInt8, UInt16, UInt32, UInt64,
    Int8, Int16, Int32, Int64,
    Float16, Float32, Float64,
    Bool
}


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


function StreamRNG(; alg::StreamRNGAlgorithm=Xoshiro256PP(), state::Union{Nothing, StreamRNGState}=nothing)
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
        rng::AbstractAKRNG,
        v::AbstractArray{T},
        backend::Backend=get_backend(v);

        # CPU settings
        max_tasks::Int=Threads.nthreads(),
        min_elems::Int=1,

        # Implementation choice
        prefer_threads::Bool=true,

        # GPU settings
        block_size::Int=256,
    )

Fill `v` in-place with pseudo-random values using `rng`.

- For [`CounterRNG`](@ref), each `v[i]` uses counter
  `rng.offset + UInt64(i - 1)` in linear indexing order, and `rng.offset` advances by `length(v)`.
- For [`StreamRNG`](@ref) with `Xoshiro256PP` (CPU backend only), `v[i]` is the `i`th output of the
  Xoshiro256++ stream from `rng.state` in linear indexing order, and `rng.state` advances by
  `length(v)` steps. Each value is converted exactly as Base's scalar `rand(::Xoshiro, T)`, so the
  result equals a sequential loop over a `Random.Xoshiro` with the same state, regardless of the
  number of tasks used.
- Without `rng`: a fresh auto-seeded `StreamRNG()` on the CPU backend. On other backends this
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
    v::AbstractArray{T},
    backend::Backend=get_backend(v);

    # CPU settings
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
    prefer_threads::Bool=true,

    # GPU settings
    block_size::Int=256,
) where T
    @argcheck T <: ALLOWED_RAND_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RAND_SCALARS)"

    if rng isa CounterRNG
        crng = rng::CounterRNG

        # Local isbits captures from mutable rng object
        seed, alg, initial_offset = crng.seed, crng.alg, crng.offset

        # One block evaluation per group of elements
        _fill_groups!(
            rand_group, seed, alg, v, initial_offset, _rand_group_size(alg, T),
            backend, max_tasks, min_elems, prefer_threads, block_size,
        )

        crng.offset += UInt64(length(v))
        return v
    end

    if rng isa StreamRNG{Xoshiro256PP}
        srng = rng::StreamRNG{Xoshiro256PP}
        @argcheck backend == CPU_BACKEND "StreamRNG with Xoshiro256PP is only supported on CPU backend"

        _xoshiro_fill_stream!(
            _xoshiro_scalar_from_uint64, srng, v, Val(XOSHIRO_RAND_LANES);
            max_tasks, min_elems,
        )
        return v
    end

    if rng isa StreamRNG
        throw(ArgumentError(
            "No rand! implementation for StreamRNG algorithm $(typeof(rng.alg)) on backend $(backend)"
        ))
    end

    throw(ArgumentError(
        "No rand! implementation for RNG type $(typeof(rng)) on backend $(backend)"
    ))
end


function rand!(
    v::AbstractArray{T},
    backend::Backend=get_backend(v);

    # CPU settings
    max_tasks::Int=Threads.nthreads(),
    min_elems::Int=1,
    prefer_threads::Bool=true,

    # GPU settings
    block_size::Int=256,
) where T
    @argcheck T <: ALLOWED_RAND_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RAND_SCALARS)"
    return _fill_default!(
        rand!, Random.rand!, v, backend;
        max_tasks, min_elems, prefer_threads, block_size,
    )
end


"""
    rand(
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
    ) where T

Allocate an array of element type `T` on `backend` with shape `dims`, fill it in-place via
[`rand!`](@ref), and return it.

Convenience overloads:
- `rng` omitted: allocates, then fills via [`rand!`](@ref) without an RNG (a fresh `StreamRNG()` on
  CPU backend, the array package's `Random.rand!` otherwise).
- `backend` omitted: defaults to `CPU_BACKEND`.
- `T` omitted: defaults by backend (`Float64` on CPU backend, `Float32` otherwise).
"""
function rand(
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
) where T
    @argcheck T <: ALLOWED_RAND_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RAND_SCALARS)"
    return _allocate_and_fill_rand(
        rand!, rng, backend, T, dims...;
        max_tasks, min_elems, prefer_threads, block_size,
    )
end


function rand(rng::AbstractAKRNG, backend::Backend, dims::Integer...; kwargs...)
    DefaultScalarType = (backend == CPU_BACKEND) ? Float64 : Float32
    rand(rng, backend, DefaultScalarType, dims...; kwargs...)
end


rand(rng::AbstractAKRNG, args...; kwargs...) = rand(rng, CPU_BACKEND, args...; kwargs...)
function rand(backend::Backend, ::Type{T}, dims::Integer...; kwargs...) where T
    @argcheck T <: ALLOWED_RAND_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RAND_SCALARS)"
    v = KernelAbstractions.allocate(backend, T, Base.map(Int, dims))
    return rand!(v, backend; kwargs...)
end
rand(backend::Backend, dims::Integer...; kwargs...) =
    rand(backend, (backend == CPU_BACKEND) ? Float64 : Float32, dims...; kwargs...)
rand(::Type{T}, dims::Integer...; kwargs...) where {T} = rand(CPU_BACKEND, T, dims...; kwargs...)
rand(dims::Integer...; kwargs...) = rand(CPU_BACKEND, dims...; kwargs...)
rand(; kwargs...) = throw(ArgumentError("rand requires at least one dimension"))


