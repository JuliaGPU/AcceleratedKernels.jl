const RANDN_ALGS = (AK.Philox(),)
const RANDN_FLOAT_TYPES_BACKEND = IS_CPU_BACKEND ? (Float16, Float32, Float64) : (Float32,)
const RANDN_LENGTHS = (0, 1, 2, 31, 32, 33, 257, 1024)


_all_finite(v) = all(isfinite, v)
_randn_reference_atol(::Type{Float16}) = 16 * eps(Float16)
_randn_reference_atol(::Type{Float32}) = 64 * eps(Float32)
_randn_reference_atol(::Type{Float64}) = 64 * eps(Float64)


function _randn_fill_reference!(
    rng,
    x::AbstractArray{T};
    counter_offset::UInt64=UInt64(0),
) where {T <: AK.ALLOWED_RANDN_SCALARS}
    @inbounds for i in eachindex(x)
        x[i] = AK.randn_scalar(rng.seed, rng.alg, counter_offset + UInt64(i - one(i)), T)
    end
    return x
end


function _assert_randn_matches_reference!(rng, x; kwargs...)
    counter_offset = rng.offset
    AK.randn!(rng, x; kwargs...)
    ref = zeros(eltype(x), size(x))
    _randn_fill_reference!(rng, ref; counter_offset)
    xa = Array(x)

    if IS_CPU_BACKEND
        @test xa == ref
    else
        # randn's Box-Muller uses explicit `fma` polynomials rather than libm, so results are
        # typically bit-identical across backends. Backends may still differ in `sqrt` or division
        # rounding, so we keep a tight absolute tolerance here rather than requiring equality.
        atol = _randn_reference_atol(eltype(xa))
        @test all(isapprox.(xa, ref; rtol=zero(atol), atol))
    end

    return x
end


@testset "randn" begin
    @testset "scalar helpers" begin
        seed = UInt64(0x123456789abcdef)
        for alg in RANDN_ALGS
            for T in RANDN_FLOAT_TYPES_BACKEND
                s0 = AK.randn_scalar(seed, alg, UInt64(42), T)
                s1 = AK.randn_scalar(seed, alg, UInt64(43), T)

                @test s0 isa T
                @test s1 isa T
                @test isfinite(s0)
                @test isfinite(s1)
                @test s0 == AK.randn_scalar(seed, alg, UInt64(42), T)
                @test s1 == AK.randn_scalar(seed, alg, UInt64(43), T)

                p0, p1 = AK.randn_pair(seed, alg, UInt64(21), T)
                @test p0 == AK.randn_scalar(seed, alg, UInt64(42), T)
                @test p1 == AK.randn_scalar(seed, alg, UInt64(43), T)
            end
        end

        @test_throws ArgumentError AK.randn_scalar(seed, AK.Philox(), UInt64(0), UInt32)
    end


    @testset "randn! explicit rng" begin
        for alg in RANDN_ALGS
            rng = AK.CounterRNG(0x123456789abcdef; alg)

            for T in RANDN_FLOAT_TYPES_BACKEND
                x1 = array_from_host(zeros(T, 2048))
                x2 = array_from_host(zeros(T, 2048))
                rng1 = AK.CounterRNG(rng.seed; alg=rng.alg)
                rng2 = AK.CounterRNG(rng.seed; alg=rng.alg)

                AK.randn!(rng1, x1; prefer_threads, block_size=64)
                AK.randn!(rng2, x2; prefer_threads, block_size=257)
                @test Array(x1) == Array(x2)
            end

            for T in RANDN_FLOAT_TYPES_BACKEND
                x1 = array_from_host(zeros(T, 2048))
                x2 = array_from_host(zeros(T, 2048))
                rng1 = AK.CounterRNG(rng.seed; alg=rng.alg)
                rng2 = AK.CounterRNG(rng.seed + UInt64(1); alg=rng.alg)

                AK.randn!(rng1, x1; prefer_threads, block_size=64)
                AK.randn!(rng2, x2; prefer_threads, block_size=64)
                @test Array(x1) != Array(x2)
            end
        end
    end


    @testset "offset and reset semantics" begin
        rng_stream = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox(), offset=UInt64(17))
        s1 = array_from_host(zeros(Float32, 99))
        s2 = array_from_host(zeros(Float32, 101))
        s12 = array_from_host(zeros(Float32, 200))

        AK.randn!(rng_stream, s1; prefer_threads, block_size=64)
        @test rng_stream.offset == UInt64(116)
        AK.randn!(rng_stream, s2; prefer_threads, block_size=64)
        @test rng_stream.offset == UInt64(217)

        rng_once = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox(), offset=UInt64(17))
        AK.randn!(rng_once, s12; prefer_threads, block_size=64)
        @test vcat(Array(s1), Array(s2)) == Array(s12)
        @test rng_once.offset == UInt64(217)

        # Two odd-length fills (second starts at an odd offset) match one fill of the combined length
        rng_split = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox())
        a = array_from_host(zeros(Float32, 5))
        b = array_from_host(zeros(Float32, 5))
        AK.randn!(rng_split, a; prefer_threads)
        AK.randn!(rng_split, b; prefer_threads)

        ab = array_from_host(zeros(Float32, 10))
        AK.randn!(AK.CounterRNG(UInt64(0x1234); alg=AK.Philox()), ab; prefer_threads)
        @test vcat(Array(a), Array(b)) == Array(ab)

        empty = array_from_host(zeros(Float32, 0))
        stream_offset = rng_stream.offset
        AK.randn!(rng_stream, empty; prefer_threads, block_size=64)
        @test rng_stream.offset == stream_offset

        @test AK.reset!(rng_stream) === rng_stream
        @test rng_stream.offset == UInt64(0)

        y1 = array_from_host(zeros(Float32, 64))
        y2 = array_from_host(zeros(Float32, 64))
        AK.randn!(rng_stream, y1; prefer_threads, block_size=64)
        AK.randn!(AK.CounterRNG(UInt64(0x1234); alg=AK.Philox()), y2; prefer_threads, block_size=64)
        @test Array(y1) == Array(y2)
    end


    @testset "shapes and views" begin
        rng = AK.CounterRNG(0x123456789abcdef; alg=AK.Philox())

        for T in RANDN_FLOAT_TYPES_BACKEND
            xnd = array_from_host(zeros(T, 7, 11, 5))
            _assert_randn_matches_reference!(rng, xnd; prefer_threads, block_size=128)
        end

        if IS_CPU_BACKEND
            for T in RANDN_FLOAT_TYPES_BACKEND
                base = zeros(T, 64)
                view_x = @view base[2:2:end]

                AK.randn!(
                    rng, view_x;
                    max_tasks=Threads.nthreads(),
                    min_elems=1,
                    prefer_threads=true,
                )

                ref_view = zeros(T, length(view_x))
                _randn_fill_reference!(
                    rng, ref_view;
                    counter_offset=rng.offset - UInt64(length(view_x)),
                )
                @test collect(view_x) == ref_view
            end
        end
    end


    @testset "randn! convenience" begin
        ref1 = array_from_host(zeros(Float32, 1024))
        ref2 = array_from_host(zeros(Float32, 1024))
        x1 = array_from_host(zeros(Float32, 1024))
        x2 = array_from_host(zeros(Float32, 1024))

        if IS_CPU_BACKEND
            # A fresh StreamRNG per call, auto-seeded from Random's default RNG
            Random.seed!(0xabcdef)
            seed1 = Random.rand(Random.default_rng(), UInt64)
            AK.randn!(_default_rng(seed1), ref1; prefer_threads, block_size=64)
            seed2 = Random.rand(Random.default_rng(), UInt64)
            AK.randn!(_default_rng(seed2), ref2; prefer_threads, block_size=64)

            Random.seed!(0xabcdef)
            AK.randn!(x1; prefer_threads, block_size=64)
            AK.randn!(x2; prefer_threads, block_size=64)
            @test Array(x1) == Array(ref1)
            @test Array(x2) == Array(ref2)
        else
            # Forwarded to the array package's own `Random.randn!`
            AK.randn!(x1; prefer_threads, block_size=64)
            AK.randn!(x2; prefer_threads, block_size=64)
            @test _all_finite(Array(x1))
            @test Array(x1) != Array(x2)
        end

        x_bad = zeros(UInt32, 16)
        @test_throws ArgumentError AK.randn!(x_bad; prefer_threads)
        @test_throws ArgumentError AK.randn!(AK.CounterRNG(0x1), x_bad; prefer_threads)
    end


    @testset "randn allocation convenience" begin
        default_alloc_type = IS_CPU_BACKEND ? Float64 : Float32

        rng = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox())
        y = AK.randn(rng, BACKEND, Float32, Int32(6), UInt16(7); prefer_threads, block_size=64)
        @test size(y) == (6, 7)
        @test eltype(y) === Float32
        @test _all_finite(Array(y))
        @test rng.offset == UInt64(length(y))

        rng_default = AK.CounterRNG(UInt64(0x99); alg=AK.Philox())
        rng_default_ref = AK.CounterRNG(UInt64(0x99); alg=AK.Philox())
        y_default = AK.randn(rng_default, BACKEND, 128; prefer_threads, block_size=64)
        y_default_ref = AK.randn(
            rng_default_ref, BACKEND, default_alloc_type, 128; prefer_threads, block_size=64
        )
        @test eltype(y_default) === default_alloc_type
        @test Array(y_default) == Array(y_default_ref)
        @test rng_default.offset == rng_default_ref.offset == UInt64(128)

        rng_alloc = AK.CounterRNG(UInt64(0x55); alg=AK.Philox())
        rng_fill = AK.CounterRNG(UInt64(0x55); alg=AK.Philox())
        y_alloc = AK.randn(rng_alloc, BACKEND, Float32, 128; prefer_threads, block_size=64)
        y_fill = array_from_host(zeros(Float32, 128))
        AK.randn!(rng_fill, y_fill; prefer_threads, block_size=64)
        @test Array(y_alloc) == Array(y_fill)
        @test rng_alloc.offset == rng_fill.offset == UInt64(128)

        rng_cpu_default = AK.CounterRNG(UInt64(0x66); alg=AK.Philox())
        rng_cpu_default_ref = AK.CounterRNG(UInt64(0x66); alg=AK.Philox())
        y_cpu_default = AK.randn(rng_cpu_default, 128; prefer_threads, block_size=64)
        y_cpu_default_ref = AK.randn(
            rng_cpu_default_ref, AK.get_backend([]), 128; prefer_threads, block_size=64
        )
        @test eltype(y_cpu_default) === Float64
        @test Array(y_cpu_default) == Array(y_cpu_default_ref)
        @test rng_cpu_default.offset == rng_cpu_default_ref.offset == UInt64(128)

        rng_cpu_typed = AK.CounterRNG(UInt64(0x77); alg=AK.Philox())
        rng_cpu_typed_ref = AK.CounterRNG(UInt64(0x77); alg=AK.Philox())
        y_cpu_typed = AK.randn(rng_cpu_typed, Float32, 128; prefer_threads, block_size=64)
        y_cpu_typed_ref = AK.randn(
            rng_cpu_typed_ref, AK.get_backend([]), Float32, 128; prefer_threads, block_size=64
        )
        @test eltype(y_cpu_typed) === Float32
        @test Array(y_cpu_typed) == Array(y_cpu_typed_ref)
        @test rng_cpu_typed.offset == rng_cpu_typed_ref.offset == UInt64(128)

        # Warm-up first call path so one-time compilation/backend init does not perturb RNG checks.
        AK.randn(BACKEND, Float32, 1; prefer_threads, block_size=64)

        # Without an explicit type, the element type defaults by backend
        x_default = AK.randn(BACKEND, 64; prefer_threads, block_size=64)
        @test eltype(x_default) === default_alloc_type
        @test size(x_default) == (64,)
        @test _all_finite(Array(x_default))

        if IS_CPU_BACKEND
            # Auto-seeded StreamRNG should match explicit seed capture from Random's default RNG
            Random.seed!(0x9abc)
            seed = Random.rand(Random.default_rng(), UInt64)
            ref = AK.randn(_default_rng(seed), BACKEND, Float32, 64; prefer_threads, block_size=64)
            Random.seed!(0x9abc)
            x = AK.randn(BACKEND, Float32, 64; prefer_threads, block_size=64)
            @test Array(x) == Array(ref)
        end

        # Convenience without backend should default to CPU backend and Float64.
        Random.seed!(0x4545)
        seed_cpu_default = Random.rand(Random.default_rng(), UInt64)
        ref_cpu_default = AK.randn(
            _default_rng(seed_cpu_default),
            AK.get_backend([]),
            Float64,
            64;
            prefer_threads,
            block_size=64,
        )
        Random.seed!(0x4545)
        x_cpu_default = AK.randn(64; prefer_threads, block_size=64)
        @test eltype(x_cpu_default) === Float64
        @test Array(x_cpu_default) == Array(ref_cpu_default)

        # Type-only convenience should default to CPU backend.
        Random.seed!(0x5656)
        seed_cpu_typed = Random.rand(Random.default_rng(), UInt64)
        ref_cpu_typed = AK.randn(
            _default_rng(seed_cpu_typed),
            AK.get_backend([]),
            Float32,
            64;
            prefer_threads,
            block_size=64,
        )
        Random.seed!(0x5656)
        x_cpu_typed_no_rng = AK.randn(Float32, 64; prefer_threads, block_size=64)
        @test eltype(x_cpu_typed_no_rng) === Float32
        @test Array(x_cpu_typed_no_rng) == Array(ref_cpu_typed)

        # Reseeding Random reproduces the auto-seeded CPU draw (other backends use their own RNG)
        if IS_CPU_BACKEND
            Random.seed!(0x7777)
            x1 = AK.randn(BACKEND, Float32, 64; prefer_threads, block_size=64)
            Random.seed!(0x7777)
            x2 = AK.randn(BACKEND, Float32, 64; prefer_threads, block_size=64)
            @test Array(x1) == Array(x2)
        end

        @test_throws ArgumentError AK.randn(AK.CounterRNG(0x1), BACKEND, UInt32, 16; prefer_threads)
        @test_throws MethodError AK.randn(
            AK.CounterRNG(0x1), BACKEND, Float32, 16; prefer_threads, bad=:kwarg
        )
        @test_throws MethodError AK.randn(BACKEND, Float32, 16; prefer_threads, bad=:kwarg)
        @test_throws MethodError AK.randn(BACKEND, 16; prefer_threads, bad=:kwarg)
        @test_throws MethodError AK.randn(16; prefer_threads, bad=:kwarg)
        @test_throws ArgumentError AK.randn()
    end


    @testset "mixed calls share no random words" begin
        # Regression: randn! precisions and rand! used to share one counter space with different
        # layouts, so a Float64 fill followed by a Float32 fill, or rand! ending on an odd element
        # followed by randn!, reused random words; across seeds the dependent values correlated
        # at ~1.0 and ~-0.6 respectively. Counter logic is backend-independent, so test on CPU.
        corr(x, y) = (xc = x .- sum(x) / length(x); yc = y .- sum(y) / length(y);
                      sum(xc .* yc) / sqrt(sum(abs2, xc) * sum(abs2, yc)))

        nseeds = 1000
        cos64, cos32, u, z2 = zeros(nseeds), zeros(nseeds), zeros(nseeds), zeros(nseeds)
        for s in 1:nseeds
            rng = AK.CounterRNG(s)
            x64 = AK.randn!(rng, zeros(Float64, 6))
            x32 = AK.randn!(rng, zeros(Float32, 6))
            cos64[s] = maximum(abs, x64[3:4]) / hypot(x64[3], x64[4])
            cos32[s] = maximum(abs, x32[1:2]) / hypot(x32[1], x32[2])

            rng = AK.CounterRNG(s)
            u[s] = AK.rand!(rng, zeros(5))[5]
            z2[s] = AK.randn!(rng, zeros(1))[1]^2
        end
        @test abs(corr(cos64, cos32)) < 0.15
        @test abs(corr(u, z2)) < 0.15
    end


    @testset "StreamRNG" begin
        if IS_CPU_BACKEND
            # Long enough for 3 tasks at the minimum elements per task, forcing the jump-ahead path
            n = 3 * AK.XOSHIRO_MIN_ELEMS_PER_TASK + 1

            # Identical values and final state regardless of the number of tasks
            for T in RANDN_FLOAT_TYPES_BACKEND
                rng1 = AK.StreamRNG(0x99)
                rngn = AK.StreamRNG(0x99)
                x1 = AK.randn!(rng1, zeros(T, n); max_tasks=1)
                xn = AK.randn!(rngn, zeros(T, n); max_tasks=3)
                @test x1 == xn
                @test rng1.state == rngn.state
            end

            # Two consecutive fills match one fill of the combined length
            rng_split = AK.StreamRNG(0x5)
            ab = vcat(AK.randn!(rng_split, zeros(5)), AK.randn!(rng_split, zeros(5)))
            @test ab == AK.randn!(AK.StreamRNG(0x5), zeros(10))
        else
            @test_throws ArgumentError AK.randn!(AK.StreamRNG(0x1), array_from_host(zeros(Float32, 16)))
        end
    end


    @testset "moments sanity" begin
        n = 200_000
        rngs = IS_CPU_BACKEND ?
               (AK.CounterRNG(0x123456789abcdef), AK.StreamRNG(0x123456789abcdef)) :
               (AK.CounterRNG(0x123456789abcdef),)

        for rng in rngs, T in RANDN_FLOAT_TYPES_BACKEND
            x = array_from_host(zeros(T, n))
            AK.randn!(rng, x; prefer_threads, block_size=128)
            xa = Float64.(Array(x))

            m = sum(xa) / length(xa)
            v = sum((xi - m)^2 for xi in xa) / length(xa)

            if T === Float16
                @test abs(m) < 0.1
                @test abs(v - one(v)) < 0.15
            else
                @test abs(m) < 0.01
                @test abs(v - one(v)) < 0.03
            end
        end
    end
end
