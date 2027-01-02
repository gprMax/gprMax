// Binary64 add, subtract, multiply and binary32 conversions for mixed DGTD.
// The Metal compiler has no double type. Store the IEEE encoding in a ulong
// and round integer significands once per operation, nearest with ties to even.
// NaNs are quieted to one canonical value. No floating-point flags are raised.
#include <metal_stdlib>
using namespace metal;

constant ulong sign64 = 1ul << 63;
constant ulong unit64 = 1ul << 52;
constant ulong inf64 = 2047ul << 52;
constant ulong nan64 = (2047ul << 52) | (1ul << 51);

inline int leading64(ulong x)
{
    return x >> 32 ? int(clz(uint(x >> 32))) : 32 + int(clz(uint(x)));
}

// Keep a sticky low bit for all bits that fall off the right-hand end.
inline ulong jam64(ulong x, int shift)
{
    if (shift <= 0) return x;
    if (shift >= 64) return ulong(x != 0);
    return (x >> shift) | ulong((x << (64 - shift)) != 0);
}

inline ulong round64(ulong x)
{
    ulong q = x >> 3;
    return q + ulong((x & 7ul) + (q & 1ul) > 4ul);
}

// The leading bit is at position 55, followed by 52 fraction bits and
// guard, round and sticky bits. A carry from rounding increments the exponent.
inline ulong pack64(ulong sign, int exponent, ulong x)
{
    if (exponent >= 2047) return sign | inf64;
    if (exponent < 1) return sign | round64(jam64(x, 1 - exponent));
    return sign | ((ulong(exponent - 1) << 52) + round64(x));
}

inline ulong add64(ulong a, ulong b)
{
    if ((a << 1) < (b << 1)) { ulong tmp = a; a = b; b = tmp; }
    ulong sign = a & sign64;
    ulong x = a & ~sign64, y = b & ~sign64;
    if (x >= inf64)
        return x > inf64 || (y == inf64 && a != b) ? nan64 : a;
    if (!y) return x ? a : a & b;
    int ex = int(x >> 52), ey = int(y >> 52);
    x = ((x & (unit64 - 1)) | (ex ? unit64 : 0ul)) << 3;
    y = ((y & (unit64 - 1)) | (ey ? unit64 : 0ul)) << 3;
    ex = max(1, ex);
    y = jam64(y, ex - max(1, ey));
    if ((a ^ b) & sign64) {
        x -= y;
        if (!x) return 0;
    } else {
        x += y;
    }
    int shift = leading64(x) - 8;
    return pack64(sign, ex - shift, shift < 0 ? jam64(x, -shift) : x << shift);
}

inline ulong sub64(ulong a, ulong b) { return add64(a, b ^ sign64); }

inline ulong mul64(ulong a, ulong b)
{
    ulong sign = (a ^ b) & sign64;
    ulong x = a & ~sign64, y = b & ~sign64;
    if (x >= inf64 || y >= inf64)
        return x > inf64 || y > inf64 || !x || !y ? nan64 : sign | inf64;
    if (!x || !y) return sign;
    int ex = int(x >> 52), ey = int(y >> 52);
    x = (x & (unit64 - 1)) | (ex ? unit64 : 0ul);
    y = (y & (unit64 - 1)) | (ey ? unit64 : 0ul);
    if (!ex) { int s = leading64(x) - 11; x <<= s; ex = 1 - s; }
    if (!ey) { int s = leading64(y) - 11; y <<= s; ey = 1 - s; }

    // 53 x 53 bits. Each cross product fits in 53 bits, including carry.
    ulong middle = (x >> 32) * uint(y) + (y >> 32) * uint(x)
                 + ((ulong(uint(x)) * uint(y)) >> 32);
    ulong high = (x >> 32) * (y >> 32) + (middle >> 32);
    ulong low = x * y;
    int carry = int(high >> 41);
    int shift = 49 + carry;
    ulong z = (high << (64 - shift)) | jam64(low, shift);
    return pack64(sign, ex + ey - 1023 + carry, z);
}

inline ulong from32(uint bits)
{
    ulong sign = ulong(bits >> 31) << 63;
    int ex = int((bits >> 23) & 255);
    uint frac = bits & 0x7fffff;
    if (ex == 255) return frac ? nan64 : sign | inf64;
    if (!ex) {
        if (!frac) return sign;
        int s = int(clz(frac)) - 8;
        ex = 1 - s;
        frac = (frac << s) & 0x7fffff;
    }
    return sign | (ulong(ex + 896) << 52) | (ulong(frac) << 29);
}

inline uint to32(ulong a)
{
    uint sign = uint(a >> 63) << 31;
    ulong x = a & ~sign64;
    if (x > inf64) return 0x7fc00000u;
    int ex = int(x >> 52) - 896;
    if (ex >= 255) return sign | 0x7f800000u;
    if (ex < -23) return sign;
    ulong sig = unit64 | (x & (unit64 - 1));
    uint rounded = uint(round64(jam64(sig, 26 + max(0, 1 - ex))));
    return sign | ((uint(max(ex - 1, 0)) << 23) + rounded);
}
