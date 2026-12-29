#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

#include "dp/fast/math.hpp"
#include "wide.hpp"

// exp, ln, and the normal distribution for sixteen floats, with about half the instructions of
// single.hpp. Small tables shorten the polynomials, and AVX-512 looks up sixteen entries at once.
// Without AVX-512, exp and ln are those of single.hpp.
namespace dp::fast {

// --- The exponential function --------------------------------------------------------------------

struct ExponentialTable {
    alignas(64) std::array<float, wide> power{};  // 2^(k / 16)
    ExponentialTable() {
        for (std::size_t k = 0; k < wide; ++k) {
            power[k] =
                static_cast<float>(exponential(static_cast<double>(k) / 16.0 * std::numbers::ln2));
        }
    }
};
inline const ExponentialTable exponential_table;

// exp(x) for an x between -87 and 88. The relative error is below 3e-7 times 1 + |x| / 10.
[[nodiscard]] inline Wide quick_exponential(const Wide x) {
#if defined(DP_FAST_AVX512)
    constexpr float shifter = 786432.0F;  // 1.5 * 2^19: rounds to a multiple of 1/16
    const Wide shifted = x * 1.44269504F + shifter;
    const Wide steps = shifted - shifter;
    const Wide r = x * 1.44269504F - steps;
    const Wide power =
        take(load_vector<Wide>(exponential_table.power.data()), std::bit_cast<WideBits>(shifted));
    const Wide change = r * (0.693147181F + r * (0.240226507F + r * 0.0555041087F));
    return std::bit_cast<Wide>(_mm512_scalef_ps(std::bit_cast<__m512>(Wide(power + power * change)),
                                                std::bit_cast<__m512>(steps)));
#else
    return detail::by_halves(x, [](const Vs half) { return exponential_in_range(half); });
#endif
}
// The same with x limited to at least -50, or to between -50 and 80. Much smaller results would
// slow a processor down.
[[nodiscard]] inline Wide falling_exponential(const Wide x) {
    return quick_exponential(maximum(x, all<Wide>(-50.0)));
}
[[nodiscard]] inline Wide safe_exponential(const Wide x) {
    return falling_exponential(minimum(x, all<Wide>(80.0)));
}

// --- The natural logarithm -----------------------------------------------------------------------

// For 32 pieces of [1, 2): a number close to 1 / x, and what its logarithm adds. The first and the
// last piece have exactly 1 and 1/2, so that the logarithm of a number close to one is accurate.
struct LogarithmTable {
    alignas(64) std::array<float, 32> per{};
    alignas(64) std::array<float, 32> log{};
    LogarithmTable() {
        for (std::size_t k = 0; k < per.size(); ++k) {
            const double middle = 1.0 + (static_cast<double>(k) + 0.5) / 32.0;
            per[k] = k == 0U ? 1.0F : (k == 31U ? 0.5F : static_cast<float>(1.0 / middle));
            log[k] = static_cast<float>(-logarithm(static_cast<double>(per[k])));
        }
    }
};
inline const LogarithmTable logarithm_table;

// ln(x) of a positive normal number. The error is below 3e-7 times 1 + |ln x|.
[[nodiscard]] inline Wide quick_logarithm(const Wide x) {
#if defined(DP_FAST_AVX512)
    const __m512 raw = std::bit_cast<__m512>(x);
    const Wide m =
        std::bit_cast<Wide>(_mm512_getmant_ps(raw, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src));
    const Wide exponent = std::bit_cast<Wide>(_mm512_getexp_ps(raw));
    const WideBits piece = std::bit_cast<WideBits>(m) >> 18;  // the lowest five bits count
    const Wide r = m * look_up(logarithm_table.per, piece) - 1.0F;
    const Wide base = exponent * 0.693147181F + look_up(logarithm_table.log, piece);
    return base + (r + r * r * (-0.5F + r * (0.33333333F - r * 0.25F)));
#else
    return detail::by_halves(x, [](const Vs half) { return logarithm(half); });
#endif
}

// --- The normal distribution ---------------------------------------------------------------------

// The part of the distribution above a half: a cubic for each of 32 pieces of [0, 5].
struct ChanceTable {
    static constexpr float per_piece = 32.0F / 5.0F;
    alignas(64) std::array<std::array<float, 32>, 4> terms{};
    ChanceTable() {
        // Each cubic passes through the four Chebyshev points of its piece.
        std::array<double, 4> x{};
        for (std::size_t k = 0; k < 4U; ++k) {
            const double angle = (static_cast<double>(k) + 0.5) * std::numbers::pi / 4.0;
            x[k] = angle < std::numbers::pi / 2.0 ? 0.5 - 0.5 * cosine(angle)
                                                  : 0.5 + 0.5 * cosine(std::numbers::pi - angle);
        }
        for (std::size_t piece = 0; piece < 32U; ++piece) {
            std::array<double, 4> y{};
            for (std::size_t k = 0; k < 4U; ++k) {
                const double at =
                    (static_cast<double>(piece) + x[k]) / static_cast<double>(per_piece);
                y[k] = normal(at).cdf - 0.5;
            }
            // Newton's divided differences, and then powers.
            for (std::size_t order = 1; order < 4U; ++order) {
                for (std::size_t k = 3; k >= order; --k) {
                    y[k] = (y[k] - y[k - 1U]) / (x[k] - x[k - order]);
                }
            }
            std::array<double, 4> powers{y[3], 0.0, 0.0, 0.0};
            for (std::size_t k = 3; k-- > 0U;) {
                for (std::size_t j = 3; j > 0U; --j) {
                    powers[j] = powers[j - 1U] - x[k] * powers[j];
                }
                powers[0] = y[k] - x[k] * powers[0];
            }
            for (std::size_t j = 0; j < 4U; ++j) {
                terms[j][piece] = static_cast<float>(powers[j]);
            }
        }
    }
};
inline const ChanceTable chance_table;

// The standard normal distribution alone. The error is below 4e-7.
[[nodiscard]] inline Wide cumulative(const Wide x) {
    const Wide place = minimum(maximum(x, -x) * ChanceTable::per_piece, all<Wide>(31.9999));
    const WideBits piece = whole(place);
    const Wide inside = place - __builtin_convertvector(piece, Wide);
    const auto term = [&](const std::size_t k) { return look_up(chance_table.terms[k], piece); };
    const Wide above_half =
        (term(0) + inside * term(1)) + inside * inside * (term(2) + inside * term(3));
    // This part has the sign of x.
    const WideBits sign =
        std::bit_cast<WideBits>(x) & (WideBits{} + std::numeric_limits<std::int32_t>::min());
    return 0.5F + std::bit_cast<Wide>(std::bit_cast<WideBits>(above_half) ^ sign);
}

// The distribution and the density, as in single.hpp. The errors are below 4e-7 and 2e-7.
[[nodiscard]] inline Normal<Wide> quick_normal(const Wide x) {
    const Wide a = minimum(maximum(x, -x), all<Wide>(9.0));
    const Wide e = quick_exponential(a * a * -0.5F);
    const Wide t = reciprocal(a * 0.2316419F + 1.0F);
    const Wide t2 = t * t;
    const Wide p = (t * -0.142248368F + 0.127414796F) +
                   ((t * -0.726576013F + 0.710706871F) + t2 * 0.530702714F) * t2;
    const Wide tail = e * t * p;
    return {x > 0.0F ? 1.0F - tail : tail, e * 0.39894228F};
}
[[nodiscard]] inline Wide density(const Wide x) {
    return falling_exponential(x * x * -0.5F) * 0.39894228F;
}

}  // namespace dp::fast
