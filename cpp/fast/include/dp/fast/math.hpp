#pragma once

#include <vector>

#include "dp/fast/simd.hpp"

// Elementary functions written out in plain arithmetic.
//
// The C library's exp, log, and erfc can differ in the last bit between versions and processors.
// These cannot, so a dataset is byte-identical wherever it is generated. Every function works on
// one double or on a vector of them.
namespace dp::fast {

namespace detail {
inline constexpr double shifter =
    6755399441055744.0;  // 1.5 * 2^52: puts an integer in the low bits
inline constexpr std::int64_t shifter_bits = 0x4338000000000000LL;
inline constexpr double ln2_high = 0.693145751953125;  // 16 bits, so small multiples are exact
inline constexpr double ln2_low = 1.42860682030941723212e-6;
}  // namespace detail

// exp(x), with x clamped to [-700, 700].
template <class V>
[[nodiscard]] inline V exponential(V x) {
    x = minimum(maximum(x, constant<V>(-700.0)), constant<V>(700.0));
    const V shifted = x * 1.4426950408889634074 + detail::shifter;
    const V count = shifted - detail::shifter;
    const V r = (x - count * detail::ln2_high) - count * detail::ln2_low;
    // Taylor series: |r| <= 0.3466, so the first omitted term is below 5e-18.
    V p = r * (1.0 / 6227020800.0) + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return p * from_bits((bits(shifted) << 52) + (std::int64_t{1023} << 52));
}

// Natural logarithm of a positive normal number.
template <class V>
[[nodiscard]] inline V logarithm(const V x) {
    const auto raw = bits(x);
    // Split x = m * 2^k with m in [sqrt(1/2), sqrt(2)).
    const auto exponent = (raw - 0x3fe6a09e667f3bcdLL) >> 52;
    const V m = from_bits(raw - (exponent << 52));
    const V k = from_bits(exponent + detail::shifter_bits) - detail::shifter;
    const V s = (m - 1.0) / (m + 1.0);
    const V z = s * s;
    // 2 * atanh(s): z <= 0.0295, so the first omitted term is below 3e-17.
    V p = z * (1.0 / 19.0) + 1.0 / 17.0;
    p = p * z + 1.0 / 15.0;
    p = p * z + 1.0 / 13.0;
    p = p * z + 1.0 / 11.0;
    p = p * z + 1.0 / 9.0;
    p = p * z + 1.0 / 7.0;
    p = p * z + 1.0 / 5.0;
    p = p * z + 1.0 / 3.0;
    return k * detail::ln2_high + (2.0 * s + (2.0 * s * z * p + k * detail::ln2_low));
}

template <class V>
struct Normal {
    V cdf;
    V pdf;
};

// Standard normal distribution and density from one exponential. The tail uses the rational
// approximation of Hart et al. (1968, no. 5666), as given by West (2005). Its error is below
// 1e-15, and its ratio tends to the correct asymptote far in the tail.
template <class V>
[[nodiscard]] inline Normal<V> normal(const V x) {
    const V a = minimum(maximum(x, V{} - x), constant<V>(37.0));
    const V e = exponential(a * a * -0.5);
    V n = a * 3.52624965998911e-02 + 0.700383064443688;
    n = n * a + 6.37396220353165;
    n = n * a + 33.912866078383;
    n = n * a + 112.079291497871;
    n = n * a + 221.213596169931;
    n = n * a + 220.206867912376;
    V d = a * 8.83883476483184e-02 + 1.75566716318264;
    d = d * a + 16.064177579207;
    d = d * a + 86.7807322029461;
    d = d * a + 296.564248779674;
    d = d * a + 637.333633378831;
    d = d * a + 793.826512519948;
    d = d * a + 440.413735824752;
    const V tail = e * n / d;
    return {x > V{} ? 1.0 - tail : tail, e * 0.39894228040143267794};
}

// Sine and cosine of an angle in [0, pi/2], for tables built once.
[[nodiscard]] double sine(double angle);
[[nodiscard]] double cosine(double angle);

struct GaussLegendre {
    std::vector<double> nodes;  // on [-1, 1], ascending
    std::vector<double> weights;
};
[[nodiscard]] GaussLegendre gauss_legendre(int count);

}  // namespace dp::fast
