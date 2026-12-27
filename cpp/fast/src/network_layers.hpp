#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include "single.hpp"

// The layers of a small network in single precision. Sizes are fixed at compile time, so that the
// compiler can keep everything in registers.
namespace dp::fast {

// Widths are padded with idle neurons to a multiple of this.
inline constexpr std::size_t width_step = 16;

// y = bias + weights * x. The weights lie column by column: first those of the first input.
template <std::size_t In, std::size_t Out>
class Layer {
   public:
    static_assert(Out % width_step == 0U);

    // `weights` holds one row per output, as in the model file.
    void set(const std::span<const double> weights, const std::span<const double> bias,
             const std::size_t inputs) {
        for (std::size_t out = 0; out < bias.size(); ++out) {
            for (std::size_t in = 0; in < inputs; ++in) {
                weights_[in * Out + out] = static_cast<float>(weights[out * inputs + in]);
            }
            bias_[out] = static_cast<float>(bias[out]);
        }
    }

    [[gnu::always_inline]] void apply(const float* const x, float* const y,
                                      const bool with_bias = true) const {
        // A sum has to wait for the one before it. Several of them therefore run side by side, and
        // are then added up in pairs.
        Vs partial[together][vectors]{};
        if (with_bias) {
#pragma GCC unroll 8
            for (std::size_t vector = 0; vector < vectors; ++vector) {
                partial[0][vector] = load_vector<Vs>(&bias_[vector * per]);
            }
        }
#pragma GCC unroll 16
        for (std::size_t in = 0; in < In; in += together) {
#pragma GCC unroll 8
            for (std::size_t next = 0; next < together; ++next) {
#pragma GCC unroll 8
                for (std::size_t vector = 0; vector < vectors; ++vector) {
                    partial[next][vector] +=
                        load_vector<Vs>(&weights_[(in + next) * Out + vector * per]) * x[in + next];
                }
            }
        }
#pragma GCC unroll 4
        for (std::size_t half = together / 2U; half > 0U; half /= 2U) {
#pragma GCC unroll 4
            for (std::size_t next = 0; next < half; ++next) {
#pragma GCC unroll 8
                for (std::size_t vector = 0; vector < vectors; ++vector) {
                    partial[next][vector] += partial[next + half][vector];
                }
            }
        }
#pragma GCC unroll 8
        for (std::size_t vector = 0; vector < vectors; ++vector) {
            store_vector<Vs>(y + vector * per, partial[0][vector]);
        }
    }

   private:
    static constexpr std::size_t per = elements<Vs>;
    static constexpr std::size_t vectors = Out / per;
    static constexpr std::size_t together =
        std::min<std::size_t>(In, std::max<std::size_t>(8U / vectors, 1U));
    static_assert(In % together == 0U && (together & (together - 1U)) == 0U);

    alignas(64) std::array<float, In * Out> weights_{};
    alignas(64) std::array<float, Out> bias_{};
};

// x / sqrt(1 + x^2), in place.
template <std::size_t Size>
[[gnu::always_inline]] inline void activate(float* const values) {
    for (std::size_t index = 0; index < Size; index += elements<Vs>) {
        const Vs x = load_vector<Vs>(values + index);
        store_vector<Vs>(values + index, x * reciprocal_root(x * x + 1.0F));
    }
}

// The same, and `slopes`, a change of the values, becomes the change of the result.
template <std::size_t Size>
[[gnu::always_inline]] inline void activate(float* const values, float* const slopes) {
    for (std::size_t index = 0; index < Size; index += elements<Vs>) {
        const Vs x = load_vector<Vs>(values + index);
        const Vs root = reciprocal_root(x * x + 1.0F);
        store_vector<Vs>(values + index, x * root);
        store_vector<Vs>(slopes + index, load_vector<Vs>(slopes + index) * (root * root * root));
    }
}

}  // namespace dp::fast
