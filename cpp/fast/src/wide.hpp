#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "single.hpp"

// Sixteen floats at a time, on every processor.
//
// The pricers for stocks with cash dividends handle sixteen points of an integral, sixteen strikes,
// or all dividends at once. With AVX-512 that is one vector. Otherwise the compiler splits it, and
// the functions of single.hpp work on both halves.
namespace dp::fast {

using Wide __attribute__((vector_size(64))) = float;
using WideBits __attribute__((vector_size(64))) = std::int32_t;
inline constexpr std::size_t wide = elements<Wide>;

// 0 to 15.
inline constexpr WideBits all_places{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

#if !defined(DP_FAST_AVX512)
namespace detail {
template <class F>
[[nodiscard]] inline Wide by_halves(const Wide x, const F& f) {
    const auto [low, high] = std::bit_cast<std::array<Vs, 2>>(x);
    return std::bit_cast<Wide>(std::array<Vs, 2>{f(low), f(high)});
}
// The numbers at sixteen places of an array.
[[nodiscard]] inline Wide read(const float* const numbers, const WideBits places) {
    const auto half = [&](const VsBits some) {
        return std::bit_cast<Vs>(_mm256_i32gather_ps(numbers, std::bit_cast<__m256i>(some), 4));
    };
    const auto [low, high] = std::bit_cast<std::array<VsBits, 2>>(places);
    return std::bit_cast<Wide>(std::array<Vs, 2>{half(low), half(high)});
}
}  // namespace detail

[[nodiscard]] inline Wide square_root(const Wide x) {
    return detail::by_halves(x, [](const Vs half) { return square_root(half); });
}
[[nodiscard]] inline Wide reciprocal(const Wide x) { return 1.0F / x; }
[[nodiscard]] inline Wide reciprocal_root(const Wide x) { return 1.0F / square_root(x); }
#endif

// The same functions for a single number, so that a formula can be written once for both.
[[nodiscard]] inline float square_root(const float x) { return std::sqrt(x); }
[[nodiscard]] inline float reciprocal(const float x) { return 1.0F / x; }
[[nodiscard]] inline float reciprocal_root(const float x) { return 1.0F / std::sqrt(x); }

// --- Sums ----------------------------------------------------------------------------------------

[[nodiscard]] inline float sum(const Wide x) {
#if defined(DP_FAST_AVX512)
    return _mm512_reduce_add_ps(std::bit_cast<__m512>(x));
#else
    float total = 0.0F;
    for (std::size_t place = 0; place < wide; ++place) {
        total += x[place];
    }
    return total;
#endif
}

// In every place, the sum of all places before it.
[[nodiscard]] inline Wide sums_before(const Wide x) {
    const Wide zero{};
    Wide s = __builtin_shufflevector(zero, x, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                     29, 30);
    s += __builtin_shufflevector(zero, s, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
                                 30);
    s += __builtin_shufflevector(zero, s, 0, 1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                 29);
    s += __builtin_shufflevector(zero, s, 0, 1, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                                 27);
    s += __builtin_shufflevector(zero, s, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23);
    return s;
}

// The sums of eight vectors, in the first eight places. The other places hold the same again.
[[nodiscard, gnu::always_inline]] inline Wide sums_of_eight(const std::array<Wide, 8>& x) {
    const auto pairs = [](const Wide a, const Wide b) {
        return Wide(__builtin_shufflevector(a, b, 0, 16, 1, 17, 4, 20, 5, 21, 8, 24, 9, 25, 12, 28,
                                            13, 29) +
                    __builtin_shufflevector(a, b, 2, 18, 3, 19, 6, 22, 7, 23, 10, 26, 11, 27, 14,
                                            30, 15, 31));
    };
    const auto fours = [](const Wide a, const Wide b) {
        return Wide(__builtin_shufflevector(a, b, 0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13,
                                            28, 29) +
                    __builtin_shufflevector(a, b, 2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14,
                                            15, 30, 31));
    };
    const Wide low = fours(pairs(x[0], x[1]), pairs(x[2], x[3]));
    const Wide high = fours(pairs(x[4], x[5]), pairs(x[6], x[7]));
    const Wide half = __builtin_shufflevector(low, high, 0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19,
                                              24, 25, 26, 27) +
                      __builtin_shufflevector(low, high, 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23,
                                              28, 29, 30, 31);
    return __builtin_shufflevector(half, half, 0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11) +
           __builtin_shufflevector(half, half, 4, 5, 6, 7, 12, 13, 14, 15, 4, 5, 6, 7, 12, 13, 14,
                                   15);
}

// --- Moving numbers between places ---------------------------------------------------------------

// Entries of a table of 32 floats, which must be aligned to 64 bytes.
[[nodiscard]] inline Wide look_up(const std::array<float, 32>& table, const WideBits index) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Wide>(_mm512_permutex2var_ps(_mm512_load_ps(table.data()),
                                                      std::bit_cast<__m512i>(index),
                                                      _mm512_load_ps(table.data() + wide)));
#else
    return detail::read(table.data(), index);
#endif
}

// In every place, the number in the place that `from` names. Places from 16 on are those of y.
[[nodiscard]] inline Wide take(const Wide x, const Wide y, const WideBits from) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Wide>(_mm512_permutex2var_ps(
        std::bit_cast<__m512>(x), std::bit_cast<__m512i>(from), std::bit_cast<__m512>(y)));
#else
    alignas(64) std::array<float, 2U * wide> both;
    store_vector<Wide>(both.data(), x);
    store_vector<Wide>(both.data() + wide, y);
    return detail::read(both.data(), from);
#endif
}
[[nodiscard]] inline Wide take(const Wide x, const WideBits from) {
#if defined(DP_FAST_AVX512)
    return std::bit_cast<Wide>(
        _mm512_permutexvar_ps(std::bit_cast<__m512i>(from), std::bit_cast<__m512>(x)));
#else
    alignas(64) std::array<float, wide> numbers;
    store_vector<Wide>(numbers.data(), x);
    return detail::read(numbers.data(), from);
#endif
}
[[nodiscard]] inline WideBits take(const WideBits x, const WideBits from) {
    return std::bit_cast<WideBits>(take(std::bit_cast<Wide>(x), from));
}
// The numbers of x, one place further back, behind `first`.
[[nodiscard]] inline Wide shifted(const Wide x, const Wide first) {
    return __builtin_shufflevector(first, x, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                   29, 30);
}
// The numbers of x, one place further forward. The last place keeps its number.
[[nodiscard]] inline Wide advanced(const Wide x) {
    return __builtin_shufflevector(x, x, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15);
}

// The vector with another number in one place. Writing the number into memory and reading the whole
// vector back would make the processor wait.
[[nodiscard]] inline Wide with(const Wide x, const std::size_t place, const float number) {
    return all_places == static_cast<std::int32_t>(place) ? Wide{} + number : x;
}

// The vector x, but with a number of y in one place.
[[nodiscard]] inline Wide with(const Wide x, const std::size_t place, const Wide y,
                               const std::size_t from) {
#if defined(DP_FAST_AVX512)
    const WideBits other = WideBits{} + static_cast<std::int32_t>(wide + from);
    return take(x, y, all_places == static_cast<std::int32_t>(place) ? other : all_places);
#else
    return with(x, place, y[from]);
#endif
}

// Makes the compiler read `object` from memory again. Spreading a stored number over a vector is a
// single load. Left alone, the compiler takes it out of the vector that was stored, with several
// shuffles.
template <class T>
inline void reload(T& object) {
    __asm__("" : "+m"(object));
}

// --- Integers and comparisons --------------------------------------------------------------------

// The integers below the numbers, which must not be negative.
[[nodiscard]] inline WideBits whole(const Wide x) { return __builtin_convertvector(x, WideBits); }

// One bit for every place in which a comparison holds.
[[nodiscard]] inline std::uint32_t bits_of(const WideBits holds) {
#if defined(DP_FAST_AVX512)
    return _mm512_movepi32_mask(std::bit_cast<__m512i>(holds));
#else
    std::uint32_t result = 0;
    for (std::size_t place = 0; place < wide; ++place) {
        result |= (holds[place] != 0 ? 1U : 0U) << place;
    }
    return result;
#endif
}

// The numbers in the places in which a comparison holds, and zero elsewhere.
[[nodiscard]] inline Wide only(const WideBits holds, const Wide x) { return holds ? x : Wide{}; }

}  // namespace dp::fast
