# The algorithms under test: the kernel algorithms the backend supports, or the threaded host
# algorithm, each with default and explicit settings; and `Auto()`.
PRED_ALGS = if TEST_KERNELS
    AK.Algorithm[
        AK.ConcurrentWrite(), AK.ConcurrentWrite(block_size=64),
        AK.ViaReduce(), AK.ViaReduce(AK.BlockReduce(block_size=64, switch_below=100))]
else
    AK.Algorithm[AK.CPUThreads.Partitioned(), AK.CPUThreads.Partitioned(max_tasks=2, min_elems=100)]
end
HOST_KERNELS || pushfirst!(PRED_ALGS, AK.Auto())

if TEST_KERNELS
    @testset "ConcurrentWrite with a smaller grid than the input" begin
        v = Base.IdentityUnitRange(-516:0)
        out = array_from_host(Int8[0])
        AK.any_kernel!(BACKEND, 64)(out, iszero, v, firstindex(v), ndrange=128)
        @test only(Array(out)) == 1
    end
end

@testset "any and all: $alg" for alg in PRED_ALGS

    Random.seed!(0)

    # Simple correctness tests
    v = array_from_host(1:100)

    @test AK.any(x->x<0, v; alg) === false
    @test AK.any(x->x>99, v; alg) === true

    @test AK.all(x->x>0, v; alg) === true
    @test AK.all(x->x<100, v; alg) === false

    # The result infers, also where `Auto()` picks the algorithm from a GPU's tuning
    @test @inferred(AK.any(x->x<0, v; alg)) === false
    @test @inferred(AK.all(x->x>0, v; alg)) === true

    for _ in 1:100
        num_elems = rand(1:100_000)
        v = array_from_host(rand(Float32, num_elems))
        @test AK.any(x->x<0, v; alg) === false
        @test AK.any(x->x<1, v; alg) === true
        @test AK.all(x->x<1, v; alg) === true
        @test AK.all(x->x<0, v; alg) === false
    end

    # Empty inputs, as Base
    e = array_from_host(Float32[])
    @test AK.any(x->x<0, e; alg) === false
    @test AK.all(x->x<0, e; alg) === true

    # Unmaterialised index ranges, which need `backend`
    x = array_from_host(rand(Float32, 1000))
    @test AK.any(i -> x[i] > 2, 1:length(x); backend=BACKEND, alg) === false
    @test AK.all(i -> x[i] < 2, 1:length(x); backend=BACKEND, alg) === true
    # Offset axes
    @test AK.any(iszero, Base.IdentityUnitRange(0:999); backend=BACKEND, alg) === true
    @test AK.all(i -> i < 1000, Base.IdentityUnitRange(0:999); backend=BACKEND, alg) === true
    v = offset_from_host(Int32.(1:1000), (-5,))
    @test AK.any(==(1000), v; alg) === true
    @test AK.all(<(1000), v; alg) === false
    v = offset_from_host(Int32[5], (-5,))
    @test AK.any(==(5), v; alg) === true
    @test AK.all(==(5), v; alg) === true

    # The predicate must return a Bool, as in Base
    @test_throws ArgumentError AK.any(identity, array_from_host(Int32[2, 3]); alg)
    @test_throws ArgumentError AK.all(identity, array_from_host(Int32[2, 3]); alg)
    # It is never called on an empty array
    @test AK.any(identity, array_from_host(Int32[]); alg) === false
    @test AK.all(identity, array_from_host(Int32[]); alg) === true

    # A reshaped view, whose wrappers `@Const` rebuilds on the device
    hr = rand(Int32(0):Int32(9), 50, 40)
    vr = vec(view(array_from_host(hr), 1:40, 1:30))
    @test AK.any(x -> x > 8, vr; alg) === any(x -> x > 8, vec(view(hr, 1:40, 1:30)))
    @test AK.all(x -> x < 10, vr; alg) === true

    # A source of a bits-union element type
    hm = rand([true, false, missing], 10_000)
    dm = array_from_host(hm)
    @test AK.any(ismissing, dm; alg) === true
    @test AK.all(x -> x !== true, dm; alg) === false
    @test AK.any(x -> x === true, array_from_host(Union{Missing, Bool}[missing, false]); alg) ===
          false

    # Test that undefined kwargs are not accepted
    @test_throws MethodError AK.any(x->x<0, v; alg, bad=:kwarg)
end

# Julia does not specialize a method on a function argument that it only passes on, so the
# methods that take the predicate name its type. Otherwise they run code compiled for any
# `Function`, in which `check_bool_result` infers the predicate's result type on every call.
# (Called by dynamic dispatch, as an inferred caller may inline past the entry point.)
@testset "predicates: no inference at run time" begin
    # The compilation time of the fastest of a few warm calls (other tasks may compile once)
    function compile_time(f, args...; kwargs...)
        invokelatest(f, args...; kwargs...)
        minimum(1:3) do _
            Base.cumulative_compile_timing(true)
            try
                t = Base.cumulative_compile_time_ns()[1]
                invokelatest(f, args...; kwargs...)
                Base.cumulative_compile_time_ns()[1] - t
            finally
                Base.cumulative_compile_timing(false)
            end
        end
    end
    v = array_from_host(rand(Float32, 1000))
    for alg in PRED_ALGS
        @test compile_time(AK.any, isnan, v; alg) == 0
        @test compile_time(AK.all, isfinite, v; alg) == 0
    end
    @test compile_time(AK.findall, isnan, v; alg=FINDALL_ALG) == 0
end
