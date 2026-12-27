#pragma once

#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "dp/fast/math.hpp"
#include "dp/fast/simd.hpp"

// Single-precision vectors, with the few functions that finding an exercise boundary needs.
//
// One instruction handles twice as many numbers as in double precision. The errors of about 1e-7 do
// little harm here: the price hardly changes with the boundary, and the formula that turns the
// boundary into a price runs in double precision.
//
// Most steps handle a single vector, so what counts is how long a result takes, not how many
// instructions overlap. The polynomials are therefore split into parts that run side by side.
namespace dp::fast {

using Vs __attribute__((vector_size(8 * lanes))) = float;
using VsBits __attribute__((vector_size(8 * lanes))) = std::int32_t;

// --- For vectors of either precision -------------------------------------------------------------

template <class V>
using Element = std::remove_cvref_t<decltype(std::declval<V&>()[0])>;

template <class V>
inline constexpr int elements = static_cast<int>(sizeof(V) / sizeof(Element<V>));

template <class V>
[[nodiscard]] inline V load_vector(const Element<V>* const source) {
    V result;
    std::memcpy(&result, source, sizeof(result));
    return result;
}

template <class V>
inline void store_vector(Element<V>* const target, const V value) {
    std::memcpy(target, &value, sizeof(value));
}

// A vector with the same number everywhere.
template <class V>
[[nodiscard]] inline V all(const double value) {
    return V{} + static_cast<Element<V>>(value);
}

// --- Single precision ----------------------------------------------------------------------------

[[nodiscard]] inline Vs maximum(const Vs left, const Vs right) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Vs>(
        _mm512_max_ps(std::bit_cast<__m512>(left), std::bit_cast<__m512>(right)));
#else
    return left > right ? left : right;
#endif
}

[[nodiscard]] inline Vs minimum(const Vs left, const Vs right) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Vs>(
        _mm512_min_ps(std::bit_cast<__m512>(left), std::bit_cast<__m512>(right)));
#else
    return left < right ? left : right;
#endif
}

[[nodiscard]] inline Vs square_root(const Vs value) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Vs>(_mm512_sqrt_ps(std::bit_cast<__m512>(value)));
#else
    return std::bit_cast<Vs>(_mm256_sqrt_ps(std::bit_cast<__m256>(value)));
#endif
}

// With AVX-512, a fast first estimate is improved by one step of Newton's method. The portable
// build does not use such estimates, because they differ between processors.
[[nodiscard]] inline Vs reciprocal(const Vs value) {
#if defined(DP_FAST_AVX512)
    const Vs estimate = std::bit_cast<Vs>(_mm512_rcp14_ps(std::bit_cast<__m512>(value)));
    return estimate * (2.0F - value * estimate);
#else
    return 1.0F / value;
#endif
}

[[nodiscard]] inline Vs reciprocal_root(const Vs value) {
#if defined(DP_FAST_AVX512)
    const Vs estimate = std::bit_cast<Vs>(_mm512_rsqrt14_ps(std::bit_cast<__m512>(value)));
    return estimate * (1.5F - 0.5F * value * estimate * estimate);
#else
    return 1.0F / square_root(value);
#endif
}

// exp(x) for an x that must be between -87 and 88. The polynomial is that of the Cephes library.
[[nodiscard]] inline Vs exponential_in_range(const Vs x) {
    constexpr float shifter = 12582912.0F;  // 1.5 * 2^23: puts an integer in the low bits
    const Vs shifted = x * 1.44269504F + shifter;
    const Vs count = shifted - shifter;
    const Vs r = (x - count * 0.693359375F) + count * 2.12194440e-4F;
    const Vs r2 = r * r;
    const Vs low = (r * 0.16666665F + 0.5F) * r2 + (r + 1.0F);
    const Vs high = (r * 1.9875691e-4F + 1.3981999e-3F) * r2 + (r * 8.3334519e-3F + 4.1665796e-2F);
    const Vs power = std::bit_cast<Vs>((std::bit_cast<VsBits>(shifted) << 23) + (127 << 23));
    return (high * (r2 * r2) + low) * power;
}

// exp(x), with x clamped to [-87, 88].
[[nodiscard]] inline Vs exponential(const Vs x) {
    return exponential_in_range(minimum(maximum(x, all<Vs>(-87.0)), all<Vs>(88.0)));
}

// Natural logarithm of a positive normal number.
[[nodiscard]] inline Vs logarithm(const Vs x) {
    const VsBits raw = std::bit_cast<VsBits>(x);
    // Split x = m * 2^k with m in [sqrt(1/2), sqrt(2)).
    const VsBits exponent = (raw - 0x3f3504f3) >> 23;
    const Vs m = std::bit_cast<Vs>(raw - (exponent << 23));
    const Vs k = __builtin_convertvector(exponent, Vs);
    const Vs s = (m - 1.0F) * reciprocal(m + 1.0F);
    const Vs z = s * s;
    const Vs p = (z * 0.4F + 0.666666667F) + (z * 0.222222222F + 0.285714286F) * (z * z);
    return k * 0.693147181F + (s * 2.0F + s * z * p);
}

// Standard normal distribution and density: Abramowitz and Stegun, formula 26.2.17. The error is
// below 1e-7.
[[nodiscard]] inline Normal<Vs> normal(const Vs x) {
    const Vs a = minimum(maximum(x, Vs{} - x), all<Vs>(12.0));
    const Vs e = exponential(a * a * -0.5F);
    const Vs t = reciprocal(a * 0.2316419F + 1.0F);
    const Vs t2 = t * t;
    const Vs p = (t * -0.142248368F + 0.127414796F) +
                 ((t * -0.726576013F + 0.710706871F) + t2 * 0.530702714F) * t2;
    const Vs tail = e * t * p;
    return {x > Vs{} ? 1.0F - tail : tail, e * 0.39894228F};
}

// --- The same names for double precision, so that a method can be written once for both ----------

[[nodiscard]] inline Vd reciprocal(const Vd value) { return 1.0 / value; }
[[nodiscard]] inline Vd reciprocal_root(const Vd value) { return 1.0 / square_root(value); }

// The square root of a number that rounding may have made slightly negative.
template <class V>
[[nodiscard]] inline V root_or_zero(const V value) {
    if constexpr (std::is_same_v<Element<V>, float>) {
        const V positive = maximum(value, all<V>(1e-30));
        return positive * reciprocal_root(positive);
    } else {
        return square_root(maximum(value, V{}));
    }
}

}  // namespace dp::fast
