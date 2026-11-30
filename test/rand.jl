const RAND_ALGS = (AK.Philox(),)
const RAND_SCALAR_TYPES_ALL = (
    UInt8, UInt16, UInt32, UInt64,
    Int8, Int16, Int32, Int64,
    Float16, Float32, Float64,
    Bool,
)
const RAND_SCALAR_TYPES_BACKEND = IS_CPU_BACKEND ?
                                  RAND_SCALAR_TYPES_ALL :
                                  (UInt8, UInt16, UInt32, UInt64, Int8, Int16, Int32, Int64, Float32, Bool)
const RUN_FLOAT16_RAND_TESTS = IS_CPU_BACKEND
const RUN_FLOAT64_RAND_TESTS = IS_CPU_BACKEND


_is_unit_interval(v) = all(x -> !isnan(x) && zero(x) <= x < one(x), v)


# AK's default RNG on the CPU backend, with an explicit seed (other backends forward to `Random`)
_default_rng(seed) = AK.StreamRNG(seed)


function _rand_fill_reference!(
    rng,
    x::AbstractArray{T};
    counter_offset::UInt64=UInt64(0),
) where {T <: AK.ALLOWED_RAND_SCALARS}
    @inbounds for i in eachindex(x)
        x[i] = AK.rand_scalar(rng.seed, rng.alg, counter_offset + UInt64(i - one(i)), T)
    end
    return x
end


function _assert_rand_matches_reference!(rng, x; kwargs...)
    counter_offset = rng.offset
    AK.rand!(rng, x; kwargs...)
    ref = zeros(eltype(x), size(x))
    _rand_fill_reference!(rng, ref; counter_offset)
    @test Array(x) == ref
    return x
end


@testset "rand" begin
    @testset "constructors" begin
        @test AK.CounterRNG(UInt32(0x1); alg=AK.Philox()) isa AK.CounterRNG{AK.Philox}
        @test AK.CounterRNG(UInt32(300)).seed == UInt64(300)
        @test AK.CounterRNG(UInt32(300)).offset == UInt64(0)
        @test AK.CounterRNG(0x1; offset=17).offset == UInt64(17)
        @test AK.CounterRNG(0x1, AK.Philox()).offset == UInt64(0)
        @test_throws ArgumentError AK.CounterRNG(-1)
        @test_throws ArgumentError AK.CounterRNG(1; offset=-1)

        Random.seed!(0x1234)
        expected_seed = Random.rand(Random.default_rng(), UInt64)
        Random.seed!(0x1234)
        rng_auto = AK.CounterRNG()
        @test rng_auto.seed == expected_seed
        @test rng_auto.alg isa AK.Philox
        @test rng_auto.offset == UInt64(0)

        rng_auto_off = AK.CounterRNG(; offset=42)
        @test rng_auto_off.offset == UInt64(42)

        x1 = array_from_host(zeros(Float32, 1024))
        x2 = array_from_host(zeros(Float32, 1024))
        AK.rand!(rng_auto, x1; prefer_threads, block_size=64)
        AK.rand!(rng_auto, x2; prefer_threads, block_size=257)
        @test rng_auto.offset == UInt64(2048)
        @test Array(x1) != Array(x2)
    end


    @testset "counter rng offset behavior" begin
        rng_stream = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox(), offset=UInt64(17))
        s1 = array_from_host(zeros(Float32, 100))
        s2 = array_from_host(zeros(Float32, 100))
        s12 = array_from_host(zeros(Float32, 200))
        AK.rand!(rng_stream, s1; prefer_threads, block_size=64)
        @test rng_stream.offset == UInt64(117)
        AK.rand!(rng_stream, s2; prefer_threads, block_size=64)
        @test rng_stream.offset == UInt64(217)

        rng_once = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox(), offset=UInt64(17))
        AK.rand!(rng_once, s12; prefer_threads, block_size=64)
        @test vcat(Array(s1), Array(s2)) == Array(s12)
        @test rng_once.offset == UInt64(217)

        empty = array_from_host(zeros(Float32, 0))
        stream_offset = rng_stream.offset
        AK.rand!(rng_stream, empty; prefer_threads, block_size=64)
        @test rng_stream.offset == stream_offset

        @test AK.reset!(rng_stream) === rng_stream
        @test rng_stream.offset == UInt64(0)

        y1 = array_from_host(zeros(Float32, 64))
        y2 = array_from_host(zeros(Float32, 64))
        AK.rand!(rng_stream, y1; prefer_threads, block_size=64)
        AK.rand!(AK.CounterRNG(UInt64(0x1234); alg=AK.Philox()), y2; prefer_threads, block_size=64)
        @test Array(y1) == Array(y2)

        mutable struct DummyRNG
            seed::UInt64
            alg::AK.Philox
            offset::UInt64
        end

        rng_dummy = DummyRNG(UInt64(0x1234), AK.Philox(), UInt64(0))
        x = array_from_host(zeros(Float32, 16))
        @test_throws MethodError AK.rand!(rng_dummy, x; prefer_threads, block_size=64)
        @test_throws MethodError AK.reset!(rng_dummy)
    end


    @testset "reset!" begin
        rng = AK.CounterRNG(0x123456789abcdef; alg=AK.Philox())
        x1 = array_from_host(zeros(Float32, 512))
        x2 = array_from_host(zeros(Float32, 512))

        AK.rand!(rng, x1; prefer_threads, block_size=64)
        @test rng.offset == UInt64(512)
        @test AK.reset!(rng) === rng
        @test rng.offset == UInt64(0)
        AK.rand!(rng, x2; prefer_threads, block_size=64)

        @test Array(x1) == Array(x2)
    end


    @testset "bit helpers" begin
        hi = UInt32(0b10101010101010101010101010101010)
        lo = UInt32(0b01010101010101010101010101010101)
        word = UInt64(hi) << 32 | UInt64(lo)

        @test AK._u32_hi(word) == hi
        @test AK._u32_lo(word) == lo
        @test AK._u64_from_u32s(lo, hi) == word
        @test AK._counter_from_index(1) == UInt64(0)
        @test AK._counter_from_index(17) == UInt64(16)

        @test AK._rand_scalar_uint_type(UInt8) === UInt32
        @test AK._rand_scalar_uint_type(UInt16) === UInt32
        @test AK._rand_scalar_uint_type(UInt32) === UInt32
        @test AK._rand_scalar_uint_type(Int8) === UInt32
        @test AK._rand_scalar_uint_type(Int16) === UInt32
        @test AK._rand_scalar_uint_type(Int32) === UInt32
        if RUN_FLOAT16_RAND_TESTS
            @test AK._rand_scalar_uint_type(Float16) === UInt32
        end
        @test AK._rand_scalar_uint_type(Float32) === UInt32
        @test AK._rand_scalar_uint_type(UInt64) === UInt64
        @test AK._rand_scalar_uint_type(Int64) === UInt64
        @test AK._rand_scalar_uint_type(Bool) === UInt32
        if RUN_FLOAT64_RAND_TESTS
            @test AK._rand_scalar_uint_type(Float64) === UInt64
        end

        @test AK._rand_scalar_from_uint(UInt8, UInt32(0xabcdef01)) == UInt8(0xab)
        @test AK._rand_scalar_from_uint(UInt16, UInt32(0xabcdef01)) == UInt16(0xabcd)
        @test AK._rand_scalar_from_uint(UInt32, 0b1010 % UInt32) == 0b1010 % UInt32
        @test AK._rand_scalar_from_uint(UInt64, 0b1010 % UInt64) == 0b1010 % UInt64
        @test AK._rand_scalar_from_uint(Int8, UInt32(0xff000000)) == Int8(-1)
        @test AK._rand_scalar_from_uint(Int16, UInt32(0xffff0000)) == Int16(-1)
        @test AK._rand_scalar_from_uint(Int32, 0b11111111111111111111111111111111 % UInt32) == Int32(-1)
        @test AK._rand_scalar_from_uint(
            Int64, 0b1111111111111111111111111111111111111111111111111111111111111111 % UInt64
        ) == Int64(-1)
        if RUN_FLOAT16_RAND_TESTS
            @test AK._rand_scalar_from_uint(Float16, UInt32(0)) == Float16(0)
        end
        @test AK._rand_scalar_from_uint(Bool, UInt32(0)) == false
        @test AK._rand_scalar_from_uint(Bool, UInt32(1)) == true

        if RUN_FLOAT16_RAND_TESTS
            @test AK.uint32_to_unit_float16(UInt32(0)) == Float16(0)
            @test Float16(0) <= AK.uint32_to_unit_float16(typemax(UInt32)) < Float16(1)
        end
        @test AK.uint32_to_unit_float32(UInt32(0)) == 0.0f0
        @test 0.0f0 <= AK.uint32_to_unit_float32(typemax(UInt32)) < 1.0f0
        if RUN_FLOAT64_RAND_TESTS
            @test AK.uint64_to_unit_float64(UInt64(0)) == 0.0
            @test 0.0 <= AK.uint64_to_unit_float64(typemax(UInt64)) < 1.0
        end
    end


    @testset "rand_uint" begin
        for alg in RAND_ALGS
            rng = AK.CounterRNG(0x123456789abcdef; alg)
            for U in (UInt32, UInt64)
                @test AK.rand_uint(rng.seed, rng.alg, UInt64(0), U) == AK.rand_uint(rng.seed, rng.alg, UInt64(0), U)
                @test AK.rand_uint(rng.seed, rng.alg, UInt64(1), U) != AK.rand_uint(rng.seed, rng.alg, UInt64(0), U)

                vals = [AK.rand_uint(rng.seed, rng.alg, UInt64(i), U) for i in 0:511]
                @test length(unique(vals)) > 460
            end
        end

        # Philox blocks come from PhiloxRNG.jl, which tests them against Random123's known-answer
        # vectors. Check AK's layout on top: block `b` is `philox4x32_10(b, 0, seed)`; 64-bit counter
        # `c` is half `c % 2` of block `c ÷ 2`; 32-bit counter `c` is lane `c % 4` of block `c ÷ 4`
        # in the 32-bit key domain
        seed = 0xabcdef1234567890
        for c in (UInt64(0), UInt64(1), UInt64(6), UInt64(1023))
            x = AK.PhiloxRNG.philox4x32_10(c >> 1, UInt64(0), seed)
            half = iseven(c) ? AK._u64_from_u32s(x[1], x[2]) : AK._u64_from_u32s(x[3], x[4])
            @test AK.rand_uint(seed, AK.Philox(), c, UInt64) == half

            y = AK.PhiloxRNG.philox4x32_10(c >> 2, UInt64(0), xor(seed, AK.PHILOX4X32_DOMAIN_U32))
            @test AK.rand_uint(seed, AK.Philox(), c, UInt32) == y[(c & 3) + 1]
        end
    end


    @testset "rand_scalar" begin
        rng = AK.CounterRNG(0x123456789abcdef; alg=AK.Philox())

        for T in RAND_SCALAR_TYPES_BACKEND
            s0 = AK.rand_scalar(rng.seed, rng.alg, UInt64(0), T)
            s1 = AK.rand_scalar(rng.seed, rng.alg, UInt64(1), T)
            @test s0 isa T
            @test s1 isa T
            @test s0 == AK.rand_scalar(rng.seed, rng.alg, UInt64(0), T)
            if !(T in (Bool, Float16, UInt8, UInt16, Int8, Int16))
                @test s0 != s1
            end
            if T <: AbstractFloat
                @test zero(T) <= s0 < one(T)
                @test zero(T) <= s1 < one(T)
            end
        end

        c = UInt64(42)
        @test AK.rand_scalar(rng.seed, rng.alg, c, UInt8) ==
              trunc(UInt8, AK.rand_uint(rng.seed, rng.alg, c, UInt32) >> 24)
        @test AK.rand_scalar(rng.seed, rng.alg, c, UInt16) ==
              trunc(UInt16, AK.rand_uint(rng.seed, rng.alg, c, UInt32) >> 16)
        @test AK.rand_scalar(rng.seed, rng.alg, c, Int8) ==
              reinterpret(Int8, trunc(UInt8, AK.rand_uint(rng.seed, rng.alg, c, UInt32) >> 24))
        @test AK.rand_scalar(rng.seed, rng.alg, c, Int16) ==
              reinterpret(Int16, trunc(UInt16, AK.rand_uint(rng.seed, rng.alg, c, UInt32) >> 16))
        @test AK.rand_scalar(rng.seed, rng.alg, c, Int32) ==
              reinterpret(Int32, AK.rand_uint(rng.seed, rng.alg, c, UInt32))
        @test AK.rand_scalar(rng.seed, rng.alg, c, Int64) ==
              reinterpret(Int64, AK.rand_uint(rng.seed, rng.alg, c, UInt64))
        if RUN_FLOAT16_RAND_TESTS
            @test AK.rand_scalar(rng.seed, rng.alg, c, Float16) == AK.uint32_to_unit_float16(
                AK.rand_uint(rng.seed, rng.alg, c, UInt32)
            )
        end
        @test AK.rand_scalar(rng.seed, rng.alg, c, Float32) == AK.uint32_to_unit_float32(
            AK.rand_uint(rng.seed, rng.alg, c, UInt32)
        )
        @test AK.rand_scalar(rng.seed, rng.alg, c, Bool) ==
              isodd(AK.rand_uint(rng.seed, rng.alg, c, UInt32))
        if RUN_FLOAT64_RAND_TESTS
            @test AK.rand_scalar(rng.seed, rng.alg, c, Float64) == AK.uint64_to_unit_float64(
                AK.rand_uint(rng.seed, rng.alg, c, UInt64)
            )
        end
        bools = [AK.rand_scalar(rng.seed, rng.alg, UInt64(i), Bool) for i in 0:511]
        @test any(identity, bools)
        @test any(!, bools)
        @test_throws ArgumentError AK.rand_scalar(rng.seed, rng.alg, UInt64(0), UInt128)
    end


    @testset "rand! explicit rng" begin
        lengths = (0, 1, 31, 32, 33, 257, 1024)
        rng = AK.CounterRNG(0x123456789abcdef; alg=AK.Philox())

        for T in RAND_SCALAR_TYPES_BACKEND
            for len in lengths
                x = array_from_host(zeros(T, len))
                _assert_rand_matches_reference!(rng, x; prefer_threads, block_size=64)
                if T <: AbstractFloat
                    @test _is_unit_interval(Array(x))
                end
            end
        end

        for T in RAND_SCALAR_TYPES_BACKEND
            x1 = array_from_host(zeros(T, 2048))
            x2 = array_from_host(zeros(T, 2048))
            rng1 = AK.CounterRNG(rng.seed; alg=rng.alg)
            rng2 = AK.CounterRNG(rng.seed; alg=rng.alg)
            AK.rand!(rng1, x1; prefer_threads, block_size=64)
            AK.rand!(rng2, x2; prefer_threads, block_size=257)
            @test Array(x1) == Array(x2)
        end

        for T in RAND_SCALAR_TYPES_BACKEND
            rng1 = AK.CounterRNG(rng.seed; alg=rng.alg)
            rng2 = AK.CounterRNG(rng.seed + UInt64(1); alg=rng.alg)
            x1 = array_from_host(zeros(T, 2048))
            x2 = array_from_host(zeros(T, 2048))
            AK.rand!(rng1, x1; prefer_threads, block_size=64)
            AK.rand!(rng2, x2; prefer_threads, block_size=64)
            @test Array(x1) != Array(x2)
        end

        begin
            rng_stream = AK.CounterRNG(0x123456789abcdef; alg=AK.Philox())
            rng_once = AK.CounterRNG(0x123456789abcdef; alg=AK.Philox())
            x1 = array_from_host(zeros(Float32, 100))
            x2 = array_from_host(zeros(Float32, 100))
            x12 = array_from_host(zeros(Float32, 200))
            AK.rand!(rng_stream, x1; prefer_threads, block_size=64)
            AK.rand!(rng_stream, x2; prefer_threads, block_size=64)
            AK.rand!(rng_once, x12; prefer_threads, block_size=64)
            @test vcat(Array(x1), Array(x2)) == Array(x12)
            @test rng_stream.offset == UInt64(200)
        end

        for T in (RUN_FLOAT16_RAND_TESTS ? (Float16, Float32, UInt64, Bool) : (Float32, UInt64, Bool))
            xnd = array_from_host(zeros(T, 7, 11, 5))
            _assert_rand_matches_reference!(rng, xnd; prefer_threads, block_size=128)
        end

        if IS_CPU_BACKEND
            for T in RAND_SCALAR_TYPES_BACKEND
                base = zeros(T, 64)
                view_x = @view base[2:2:end]
                AK.rand!(
                    rng, view_x;
                    max_tasks=Threads.nthreads(),
                    min_elems=1,
                    prefer_threads=true
                )
                ref_view = zeros(T, length(view_x))
                _rand_fill_reference!(
                    rng, ref_view;
                    counter_offset=rng.offset - UInt64(length(view_x)),
                )
                @test collect(view_x) == ref_view
            end
        end
    end


    @testset "StreamRNG" begin
        if IS_CPU_BACKEND
            # Long enough for 3 tasks at the minimum elements per task, forcing the jump-ahead path
            n = 3 * AK.XOSHIRO_MIN_ELEMS_PER_TASK + 1

            # Matches a sequential scalar loop over Base's Xoshiro from the same state, for every type.
            # The next draw checks the advanced state.
            for T in RAND_SCALAR_TYPES_ALL
                rng = AK.StreamRNG(0x1234)
                st = rng.state
                xoshiro = Random.Xoshiro(st.s0, st.s1, st.s2, st.s3)

                x = AK.rand!(rng, zeros(T, n); max_tasks=3)
                @test x == [rand(xoshiro, T) for _ in 1:n]
                @test AK.rand!(rng, zeros(UInt64, 1))[1] == rand(xoshiro, UInt64)
            end

            # Identical values and final state regardless of the number of tasks
            rng1 = AK.StreamRNG(0x99)
            rngn = AK.StreamRNG(0x99)
            x1 = AK.rand!(rng1, zeros(n); max_tasks=1)
            xn = AK.rand!(rngn, zeros(n); max_tasks=3)
            @test x1 == xn
            @test rng1.state == rngn.state

            # Two consecutive fills match one fill of the combined length
            rng_split = AK.StreamRNG(0x5)
            ab = vcat(AK.rand!(rng_split, zeros(5)), AK.rand!(rng_split, zeros(5)))
            @test ab == AK.rand!(AK.StreamRNG(0x5), zeros(10))
        else
            @test_throws ArgumentError AK.rand!(AK.StreamRNG(0x1), array_from_host(zeros(Float32, 16)))
        end
    end


    @testset "rand! convenience" begin
        ref1 = array_from_host(zeros(Float32, 1024))
        ref2 = array_from_host(zeros(Float32, 1024))
        x1 = array_from_host(zeros(Float32, 1024))
        x2 = array_from_host(zeros(Float32, 1024))

        if IS_CPU_BACKEND
            # A fresh StreamRNG per call, auto-seeded from Random's default RNG
            Random.seed!(0xabcdef)
            seed1 = Random.rand(Random.default_rng(), UInt64)
            AK.rand!(_default_rng(seed1), ref1; prefer_threads, block_size=64)
            seed2 = Random.rand(Random.default_rng(), UInt64)
            AK.rand!(_default_rng(seed2), ref2; prefer_threads, block_size=64)

            Random.seed!(0xabcdef)
            AK.rand!(x1; prefer_threads, block_size=64)
            AK.rand!(x2; prefer_threads, block_size=64)
            @test Array(x1) == Array(ref1)
            @test Array(x2) == Array(ref2)
        else
            # Forwarded to the array package's own `Random.rand!`
            AK.rand!(x1; prefer_threads, block_size=64)
            AK.rand!(x2; prefer_threads, block_size=64)
            @test _is_unit_interval(Array(x1))
            @test Array(x1) != Array(x2)
        end

        x_bad = zeros(UInt128, 16)
        @test_throws ArgumentError AK.rand!(x_bad; prefer_threads)
        @test_throws ArgumentError AK.rand!(AK.CounterRNG(0x1), x_bad; prefer_threads)
    end


    @testset "rand allocation convenience" begin
        default_alloc_type = IS_CPU_BACKEND ? Float64 : Float32

        rng = AK.CounterRNG(UInt64(0x1234); alg=AK.Philox())
        y = AK.rand(rng, BACKEND, Float32, Int32(6), UInt16(7); prefer_threads, block_size=64)
        @test size(y) == (6, 7)
        @test eltype(y) === Float32
        @test _is_unit_interval(Array(y))
        @test rng.offset == UInt64(length(y))

        rng_default = AK.CounterRNG(UInt64(0x99); alg=AK.Philox())
        rng_default_ref = AK.CounterRNG(UInt64(0x99); alg=AK.Philox())
        y_default = AK.rand(rng_default, BACKEND, 128; prefer_threads, block_size=64)
        y_default_ref = AK.rand(
            rng_default_ref, BACKEND, default_alloc_type, 128; prefer_threads, block_size=64
        )
        @test eltype(y_default) === default_alloc_type
        @test Array(y_default) == Array(y_default_ref)
        @test rng_default.offset == rng_default_ref.offset == UInt64(128)

        rng_alloc = AK.CounterRNG(UInt64(0x55); alg=AK.Philox())
        rng_fill = AK.CounterRNG(UInt64(0x55); alg=AK.Philox())
        y_alloc = AK.rand(rng_alloc, BACKEND, Float32, 128; prefer_threads, block_size=64)
        y_fill = array_from_host(zeros(Float32, 128))
        AK.rand!(rng_fill, y_fill; prefer_threads, block_size=64)
        @test Array(y_alloc) == Array(y_fill)
        @test rng_alloc.offset == rng_fill.offset == UInt64(128)

        rng_cpu_default = AK.CounterRNG(UInt64(0x66); alg=AK.Philox())
        rng_cpu_default_ref = AK.CounterRNG(UInt64(0x66); alg=AK.Philox())
        y_cpu_default = AK.rand(rng_cpu_default, 128; prefer_threads, block_size=64)
        y_cpu_default_ref = AK.rand(
            rng_cpu_default_ref, AK.get_backend([]), 128; prefer_threads, block_size=64
        )
        @test eltype(y_cpu_default) === Float64
        @test Array(y_cpu_default) == Array(y_cpu_default_ref)
        @test rng_cpu_default.offset == rng_cpu_default_ref.offset == UInt64(128)

        rng_cpu_typed = AK.CounterRNG(UInt64(0x77); alg=AK.Philox())
        rng_cpu_typed_ref = AK.CounterRNG(UInt64(0x77); alg=AK.Philox())
        y_cpu_typed = AK.rand(rng_cpu_typed, Float32, 128; prefer_threads, block_size=64)
        y_cpu_typed_ref = AK.rand(
            rng_cpu_typed_ref, AK.get_backend([]), Float32, 128; prefer_threads, block_size=64
        )
        @test eltype(y_cpu_typed) === Float32
        @test Array(y_cpu_typed) == Array(y_cpu_typed_ref)
        @test rng_cpu_typed.offset == rng_cpu_typed_ref.offset == UInt64(128)

        # Warm-up first call path so one-time compilation/backend init does not perturb RNG checks.
        AK.rand(BACKEND, Float32, 1; prefer_threads, block_size=64)

        # Without an explicit type, the element type defaults by backend
        x_default = AK.rand(BACKEND, 64; prefer_threads, block_size=64)
        @test eltype(x_default) === default_alloc_type
        @test size(x_default) == (64,)
        @test _is_unit_interval(Array(x_default))

        if IS_CPU_BACKEND
            # Auto-seeded StreamRNG should match explicit seed capture from Random's default RNG
            Random.seed!(0x9abc)
            seed = Random.rand(Random.default_rng(), UInt64)
            ref = AK.rand(_default_rng(seed), BACKEND, Float32, 64; prefer_threads, block_size=64)
            Random.seed!(0x9abc)
            x = AK.rand(BACKEND, Float32, 64; prefer_threads, block_size=64)
            @test Array(x) == Array(ref)
        end

        # Convenience without backend should default to CPU backend and Float64.
        Random.seed!(0x4545)
        seed_cpu_default = Random.rand(Random.default_rng(), UInt64)
        ref_cpu_default = AK.rand(
            _default_rng(seed_cpu_default),
            AK.get_backend([]),
            Float64,
            64;
            prefer_threads,
            block_size=64,
        )
        Random.seed!(0x4545)
        x_cpu_default = AK.rand(64; prefer_threads, block_size=64)
        @test eltype(x_cpu_default) === Float64
        @test Array(x_cpu_default) == Array(ref_cpu_default)

        # Type-only convenience should default to CPU backend.
        Random.seed!(0x5656)
        seed_cpu_typed = Random.rand(Random.default_rng(), UInt64)
        ref_cpu_typed = AK.rand(
            _default_rng(seed_cpu_typed),
            AK.get_backend([]),
            Float32,
            64;
            prefer_threads,
            block_size=64,
        )
        Random.seed!(0x5656)
        x_cpu_typed_no_rng = AK.rand(Float32, 64; prefer_threads, block_size=64)
        @test eltype(x_cpu_typed_no_rng) === Float32
        @test Array(x_cpu_typed_no_rng) == Array(ref_cpu_typed)

        # Reseeding Random reproduces the auto-seeded CPU draw (other backends use their own RNG)
        if IS_CPU_BACKEND
            Random.seed!(0x7777)
            x1 = AK.rand(BACKEND, Float32, 64; prefer_threads, block_size=64)
            Random.seed!(0x7777)
            x2 = AK.rand(BACKEND, Float32, 64; prefer_threads, block_size=64)
            @test Array(x1) == Array(x2)
        end

        @test_throws ArgumentError AK.rand(AK.CounterRNG(0x1), BACKEND, UInt128, 16; prefer_threads)
        @test_throws MethodError AK.rand(AK.CounterRNG(0x1), BACKEND, Float32, 16; prefer_threads, bad=:kwarg)
        @test_throws MethodError AK.rand(BACKEND, Float32, 16; prefer_threads, bad=:kwarg)
        @test_throws MethodError AK.rand(BACKEND, 16; prefer_threads, bad=:kwarg)
        @test_throws MethodError AK.rand(16; prefer_threads, bad=:kwarg)
        @test_throws ArgumentError AK.rand()
    end
end
