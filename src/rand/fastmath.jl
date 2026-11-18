# Fast, device-friendly log and sincospi for Box-Muller, operating directly on raw random bits.
# Avoids libm calls and Float64 widening, and uses explicit `fma` so results are bit-identical
# across backends.
#
# Adapted from PhiloxRNG.jl: https://github.com/medyan-dev/PhiloxRNG.jl
# License is MIT: Copyright (c) 2024 Nathan Zimmerberg, Patrick Kelly, and contributors
#
# The log polynomial, ln2 splitting and reconstruction are in turn adapted from fdlibm's
# e_log.c / e_logf.c (Sun Microsystems, 1993): https://github.com/JuliaMath/openlibm


# Polynomial coefficients for log(1+f), from fdlibm
const FASTLOG_POLY_F32 = (0.6666666f0, 0.40000972f0, 0.28498787f0, 0.24279079f0)
const FASTLOG_POLY_F64 = (
    6.666666666666735130e-01,
    3.999999999940941908e-01,
    2.857142874366239149e-01,
    2.222219843214978396e-01,
    1.818357216161805012e-01,
    1.531383769920937332e-01,
    1.479819860511658591e-01,
)

# log(2) split into high and low parts for an accurate k*log(2)
const FASTLOG_LN2_HI_F32 = 0.6931381f0
const FASTLOG_LN2_LO_F32 = 9.058001f-6
const FASTLOG_LN2_HI_F64 = 6.93147180369123816490e-01
const FASTLOG_LN2_LO_F64 = 1.90821492927058770002e-10

# Bit patterns of sqrt(0.5), used to centre the reduced argument (1+f) on [sqrt(2)/2, sqrt(2))
const FASTLOG_SQRT_HALF_I32 = reinterpret(Int32, Float32(sqrt(0.5)))
const FASTLOG_SQRT_HALF_I64 = reinterpret(Int64, sqrt(0.5))

# Minimax coefficients (in y^2) for sin(pi*y)/y and cos(pi*y) on y in [0, 0.25]
const FASTSINCOSPI_SIN_POLY_F32 = (3.1415927f0, -5.167708f0, 2.5497673f0, -0.58907866f0)
const FASTSINCOSPI_COS_POLY_F32 = (1.0f0, -4.934788f0, 4.057578f0, -1.3061346f0)
const FASTSINCOSPI_SIN_POLY_F64 = (
    3.141592653589793,
    -5.167712780049954,
    2.5501640398733785,
    -0.5992645289398095,
    0.08214586918507949,
    -0.007370021659123395,
    0.0004615322405282014,
)
const FASTSINCOSPI_COS_POLY_F64 = (
    1.0,
    -4.934802200544605,
    4.0587121263978485,
    -1.3352627670374702,
    0.23533054723811608,
    -0.025804938901032953,
    0.0019068114005246046,
)

# Scales mapping raw bits onto the left-open unit interval (0, 1]
const LEFT_OPEN01_SCALE_F32 = ldexp(Float32(1), -32)
const LEFT_OPEN01_OFFSET_F32 = ldexp(Float32(1), -33)
const LEFT_OPEN01_SCALE_F64 = ldexp(Float64(1), -64)
const LEFT_OPEN01_OFFSET_F64 = ldexp(Float64(1), -65)

# Scales mapping the octant-masked raw bits onto the reduced argument y in (0, 0.25)
const FASTSINCOSPI_SCALE_F32 = ldexp(Float32(1), -34)
const FASTSINCOSPI_OFFSET_F32 = ldexp(Float32(1), -32)
const FASTSINCOSPI_SCALE_F64 = ldexp(Float64(1), -66)
const FASTSINCOSPI_OFFSET_F64 = ldexp(Float64(1), -64)


# Horner's method with explicit `fma`. `Base.evalpoly` uses `muladd`, which lets the compiler
# decide whether to fuse; that can differ by an ulp between backends, so we force fusion here.
@inline function _fma_evalpoly(x::T, p::NTuple{4, T})::T where {T <: AbstractFloat}
    return fma(x, fma(x, fma(x, p[4], p[3]), p[2]), p[1])
end


@inline function _fma_evalpoly(x::T, p::NTuple{7, T})::T where {T <: AbstractFloat}
    return fma(x, fma(x, fma(x, fma(x, fma(x, fma(x, p[7], p[6]), p[5]), p[4]), p[3]), p[2]), p[1])
end


# Convert random UInt32 bits to Float32 in (0, 1] as (u + 0.5) * 2^-32. Never returns zero, so
# the result is always safe to pass to log.
@inline function _uint32_to_left_open_unit_float32(u::UInt32)::Float32
    return fma(Float32(u), LEFT_OPEN01_SCALE_F32, LEFT_OPEN01_OFFSET_F32)
end


# Convert random UInt64 bits to Float64 in (0, 1] as (u + 0.5) * 2^-64.
@inline function _uint64_to_left_open_unit_float64(u::UInt64)::Float64
    return fma(Float64(u), LEFT_OPEN01_SCALE_F64, LEFT_OPEN01_OFFSET_F64)
end


#=
Compute log(x) for x = _uint32_to_left_open_unit_float32(u) in (0, 1], without libm.

1) Decompose x = 2^k * (1+f), where sqrt(2)/2 <= 1+f < sqrt(2)
2) Approximate log(1+f) with a polynomial in s = f/(2+f)
3) Reconstruct log(x) = k*log(2) + log(1+f), with log(2) split into high and low parts

When k == 0 (x close to 1), f is instead taken directly from the complementary bits as
-_uint32_to_left_open_unit_float32(~u), which avoids cancellation in x - 1.
=#
@inline function _fast_log(::Type{Float32}, u::UInt32)::Float32
    x = _uint32_to_left_open_unit_float32(u)

    # Subtracting sqrt(0.5)'s bit pattern makes k step down by one at each power-of-two boundary
    # below sqrt(0.5); shifting out the 23 mantissa bits leaves k.
    ix = reinterpret(Int32, x) - FASTLOG_SQRT_HALF_I32
    k = ix >> Int32(23)

    # Masking keeps the mantissa bits of x; adding sqrt(0.5) back restores 1+f with an exponent of
    # -1 or 0 (a borrow from the subtraction above propagates into the exponent field).
    f_std = reinterpret(Float32, (ix & Int32(0x007fffff)) + FASTLOG_SQRT_HALF_I32) - 1.0f0
    f_comp = -_uint32_to_left_open_unit_float32(~u)
    f = ifelse(k == Int32(0), f_comp, f_std)

    # log(1+f) = f - f^2/2 + s*(f^2/2 + R), with s = f/(2+f), R = s^2 * poly(s^2)
    s = f / (2.0f0 + f)
    z = s * s
    hfsq = 0.5f0 * f * f
    hfsq_r = fma(z, _fma_evalpoly(z, FASTLOG_POLY_F32), hfsq)

    k_f32 = Float32(k)
    return fma(k_f32, FASTLOG_LN2_HI_F32, f - (hfsq - fma(s, hfsq_r, k_f32 * FASTLOG_LN2_LO_F32)))
end


# Float64 version of the above, for x = _uint64_to_left_open_unit_float64(u)
@inline function _fast_log(::Type{Float64}, u::UInt64)::Float64
    x = _uint64_to_left_open_unit_float64(u)

    ix = reinterpret(Int64, x) - FASTLOG_SQRT_HALF_I64
    k = ix >> Int64(52)

    f_std = reinterpret(Float64, (ix & Int64(0x000fffffffffffff)) + FASTLOG_SQRT_HALF_I64) - 1.0
    f_comp = -_uint64_to_left_open_unit_float64(~u)
    f = ifelse(k == Int64(0), f_comp, f_std)

    s = f / (2.0 + f)
    z = s * s
    hfsq = 0.5 * f * f
    hfsq_r = fma(z, _fma_evalpoly(z, FASTLOG_POLY_F64), hfsq)

    k_f64 = Float64(k)
    return fma(k_f64, FASTLOG_LN2_HI_F64, f - (hfsq - fma(s, hfsq_r, k_f64 * FASTLOG_LN2_LO_F64)))
end


#=
Map 2^N raw bits to (sin(theta), cos(theta)) for theta uniformly spaced around the unit circle,
with no point landing exactly on an axis.

1) The 3 rightmost bits of u select one of 8 octants (pi/4 each)
2) The remaining bits give the reduced argument y in (0, 0.25), biased by half a step to avoid y == 0
3) Polynomials evaluate sin(pi*y) and cos(pi*y), then each octant bit applies one operation:
   - bit 0: swap sin and cos
   - bit 1: negate sin
   - bit 2: negate cos

The octants are not in geometric order, but the points are uniformly distributed regardless.
=#
@inline function _fast_sincospi(::Type{Float32}, u::UInt32)::Tuple{Float32, Float32}
    y = fma(Float32(u & ~UInt32(0x7)), FASTSINCOSPI_SCALE_F32, FASTSINCOSPI_OFFSET_F32)
    y2 = y * y
    sin_raw = y * _fma_evalpoly(y2, FASTSINCOSPI_SIN_POLY_F32)
    cos_raw = _fma_evalpoly(y2, FASTSINCOSPI_COS_POLY_F32)
    return _sincospi_apply_octant(u % UInt8, sin_raw, cos_raw)
end


# Float64 version of the above, using 61 bits for the reduced argument
@inline function _fast_sincospi(::Type{Float64}, u::UInt64)::Tuple{Float64, Float64}
    y = fma(Float64(u & ~UInt64(0x7)), FASTSINCOSPI_SCALE_F64, FASTSINCOSPI_OFFSET_F64)
    y2 = y * y
    sin_raw = y * _fma_evalpoly(y2, FASTSINCOSPI_SIN_POLY_F64)
    cos_raw = _fma_evalpoly(y2, FASTSINCOSPI_COS_POLY_F64)
    return _sincospi_apply_octant(u % UInt8, sin_raw, cos_raw)
end


# Branch-free octant reconstruction from the 3 rightmost bits of `octant`
@inline function _sincospi_apply_octant(
    octant::UInt8,
    sin_raw::T,
    cos_raw::T,
)::Tuple{T, T} where {T <: AbstractFloat}
    swap = !iszero(octant & UInt8(0x1))
    sin_neg = !iszero(octant & UInt8(0x2))
    cos_neg = !iszero(octant & UInt8(0x4))

    s = ifelse(swap, cos_raw, sin_raw)
    c = ifelse(swap, sin_raw, cos_raw)

    return ifelse(sin_neg, -s, s), ifelse(cos_neg, -c, c)
end
