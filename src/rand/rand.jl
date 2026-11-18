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


"""
    CounterRNGAlgorithm

Abstract supertype for algorithms used by [`CounterRNG`](@ref).

To define a custom counter-based RNG algorithm, subtype `CounterRNGAlgorithm` and implement
[`rand_uint`](@ref) for both `UInt32` and `UInt64` outputs.
"""
abstract type CounterRNGAlgorithm end


"""
    StreamRNGAlgorithm

Abstract supertype for algorithms used by [`StreamRNG`](@ref).
"""
abstract type StreamRNGAlgorithm end


"""
    StreamRNGState

Abstract supertype for mutable stream RNG state objects stored by [`StreamRNG`](@ref).
"""
abstract type StreamRNGState end


"""
    stream_init_state(seed::UInt64, alg::StreamRNGAlgorithm) -> StreamRNGState

Extension point for stream RNG algorithms to build their initial mutable state from `seed`.
"""
@inline function stream_init_state(seed::UInt64, alg::StreamRNGAlgorithm)::StreamRNGState
    throw(ArgumentError("No stream_init_state implementation for RNG algorithm: $(typeof(alg))"))
end


"""
    StreamRNG(seed::Integer; alg::StreamRNGAlgorithm, state::Union{Nothing, StreamRNGState}=nothing)

Stateful stream RNG container.

`StreamRNG` stores:
- `seed`
- algorithm (`alg`)
- mutable stream state (`state::StreamRNGState`)

If `state` is not provided, it is initialised via [`stream_init_state`](@ref).
"""
mutable struct StreamRNG{A <: StreamRNGAlgorithm} <: AbstractAKRNG
    const seed::UInt64
    const alg::A
    state::StreamRNGState
end


function StreamRNG(
    seed::Integer;
    alg::StreamRNGAlgorithm,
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
include("threefry.jl")
include("rand_cpu.jl")

# Normally distributed scalar generators and randn!
include("fastmath.jl")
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
- For `StreamRNG{Xoshiro256PP}`, only CPU backend + dense arrays are currently supported, and
  `rng.state` is advanced by the CPU stream implementation.

Supported scalar element types are:
- `UInt8`, `UInt16`, `UInt32`, `UInt64`
- `Int8`, `Int16`, `Int32`, `Int64`
- `Float16`, `Float32`, `Float64`
- `Bool`

Semantics:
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

        foreachindex(
            v, backend;
            max_tasks, min_elems, prefer_threads, block_size,
        ) do i
            @inbounds v[i] = rand_scalar(seed, alg, initial_offset + _counter_from_index(i), T)
        end

        crng.offset += UInt64(length(v))
        return v
    end

    if rng isa StreamRNG{Xoshiro256PP}
        srng = rng::StreamRNG{Xoshiro256PP}
        @argcheck backend == CPU_BACKEND "StreamRNG with Xoshiro256PP is only supported on CPU backend"
        @argcheck v isa DenseArray "StreamRNG with Xoshiro256PP currently supports dense arrays only"

        _rand_cpu_xoshiro!(vec(v), srng; max_tasks, min_elems)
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


rand!(v::AbstractArray, args...; kwargs...) = rand!(
    _default_rng_from_backend(get_backend(v)), v, args...; kwargs...
)


"""
    rand(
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
[`rand!`](@ref), and return it.

Convenience overloads:
- `rng` omitted: uses a fresh `CounterRNG()`.
- `backend` omitted: defaults to `CPU_BACKEND`.
- `T` omitted: defaults by backend (`Float64` on CPU backend, `Float32` otherwise).
"""
function rand(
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
    @argcheck T <: ALLOWED_RAND_SCALARS "Unsupported eltype $T. Supported: $(ALLOWED_RAND_SCALARS)"
    return _allocate_and_fill_rand(
        rand!, rng, backend, T, dims...;
        max_tasks, min_elems, prefer_threads, block_size,
    )
end


function rand(rng::CounterRNG, backend::Backend, dims::Integer...; kwargs...)
    DefaultScalarType = (backend == CPU_BACKEND) ? Float64 : Float32
    rand(rng, backend, DefaultScalarType, dims...; kwargs...)
end


rand(rng::CounterRNG, args...; kwargs...) = rand(rng, CPU_BACKEND, args...; kwargs...)
rand(backend::Backend, args...; kwargs...) = rand(CounterRNG(), backend, args...; kwargs...)
rand(::Type{T}, dims::Integer...; kwargs...) where {T} = rand(CPU_BACKEND, T, dims...; kwargs...)
rand(dims::Integer...; kwargs...) = rand(CPU_BACKEND, dims...; kwargs...)
rand(; kwargs...) = throw(ArgumentError("rand requires at least one dimension"))


