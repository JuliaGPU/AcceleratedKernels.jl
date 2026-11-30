# Philox4x32-10 (Random123), evaluated by PhiloxRNG.jl: 128-bit counter, 64-bit key (the seed),
# 128 random bits per block
struct Philox <: CounterRNGAlgorithm end


# 32-bit outputs pack 4 per block and 64-bit outputs 2 per block, so the two layouts use separate
# key domains (SHA-512 initial hash value, nothing up the sleeve)
const PHILOX4X32_DOMAIN_U32 = 0x510e527fade682d1


# Evaluate block `block` of the stream for `seed`: the seed is the 64-bit key, and the block index
# fills the low 64 bits of the counter
@inline function _philox4x32_block(seed::UInt64, block::UInt64)::NTuple{4, UInt32}
    return PhiloxRNG.philox4x32_10(block, UInt64(0), seed)
end


# Counter `c` is lane `c % 4` of block `c ÷ 4`, in the 32-bit key domain
@inline function rand_uint(
    seed::UInt64,
    alg::Philox,
    counter::UInt64,
    ::Type{UInt32},
)::UInt32
    x = _philox4x32_block(xor(seed, PHILOX4X32_DOMAIN_U32), counter >> 2)
    lane = counter & UInt64(0x3)
    return ifelse(lane == 0, x[1], ifelse(lane == 1, x[2], ifelse(lane == 2, x[3], x[4])))
end


# Counter `c` is half `c % 2` of block `c ÷ 2`
@inline function rand_uint(
    seed::UInt64,
    alg::Philox,
    counter::UInt64,
    ::Type{UInt64},
)::UInt64
    x = _philox4x32_block(seed, counter >> 1)
    return iseven(counter) ? _u64_from_u32s(x[1], x[2]) : _u64_from_u32s(x[3], x[4])
end


# Elements per group in `rand!`: 32-bit scalars fill 4 elements per block, 64-bit scalars 2
@inline function _rand_group_size(::Philox, ::Type{T}) where {T}
    return _rand_scalar_uint_type(T) === UInt32 ? Val(4) : Val(2)
end


# All scalars from block `group`, identical to `rand_scalar` at counters `group * G` onwards
@inline function rand_group(seed::UInt64, alg::Philox, group::UInt64, ::Type{T}) where {T}
    if _rand_scalar_uint_type(T) === UInt32
        x = _philox4x32_block(xor(seed, PHILOX4X32_DOMAIN_U32), group)
        return Base.map(u -> _rand_scalar_from_uint(T, u), x)
    else
        x = _philox4x32_block(seed, group)
        return (
            _rand_scalar_from_uint(T, _u64_from_u32s(x[1], x[2])),
            _rand_scalar_from_uint(T, _u64_from_u32s(x[3], x[4])),
        )
    end
end
