#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../apps/sampling.hpp"
#include "../src/dividend_network.hpp"

// Weights that nobody trained, in the order of a model file. `size` is about how large the
// corrections of the boundary are, in standard deviations.
template <std::size_t Width>
[[nodiscard]] inline std::vector<double> random_weights(const double size,
                                                        const std::uint64_t seed) {
    using dp::fast::correction_terms;
    using dp::fast::late_correction_terms;
    using dp::fast::NetworkInputs;
    RowRandom random(seed, 0, 0);
    std::vector<double> weights;
    // One row for each output, and then the constants.
    const auto layer = [&](const std::size_t inputs, const std::size_t outputs, const auto& scale,
                           const bool constants) {
        for (std::size_t output = 0; output < outputs; ++output) {
            for (std::size_t input = 0; input < inputs; ++input) {
                weights.push_back(scale(output) * random.between(-1.7, 1.7));
            }
        }
        for (std::size_t output = 0; constants && output < outputs; ++output) {
            weights.push_back(scale(output) * random.between(-1.7, 1.7));
        }
    };
    const auto all_equal = [](const double x) { return [x](std::size_t) { return x; }; };
    // A hidden unit is at least 1.
    const double by_unit = 0.25 * size;
    layer(NetworkInputs::whole, Width, all_equal(0.5), true);
    // The curve before expiry is smooth, so its higher terms are small.
    layer(
        Width, late_correction_terms,
        [&](const std::size_t term) { return by_unit * std::pow(0.4, static_cast<double>(term)); },
        true);
    layer(NetworkInputs::whole + NetworkInputs::period, Width, all_equal(0.3), true);
    layer(NetworkInputs::period, correction_terms, all_equal(size), true);
    layer(Width, correction_terms, all_equal(by_unit), false);
    return weights;
}
