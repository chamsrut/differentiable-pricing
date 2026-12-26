#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include "dp/fast/contract.hpp"

// How far one set of prices, deltas, and vegas is from another.

[[nodiscard]] inline double quantile(std::vector<double>& values, const double fraction) {
    const auto position =
        static_cast<std::ptrdiff_t>(std::ceil(fraction * static_cast<double>(values.size())) - 1.0);
    const auto element = values.begin() + std::max<std::ptrdiff_t>(position, 0);
    std::nth_element(values.begin(), element, values.end());
    return *element;
}

[[nodiscard]] inline std::string summary(const char* const name, std::vector<double> errors) {
    double squares = 0.0;
    for (double& error : errors) {
        // A result that is not a number must not disappear in the sorting below.
        error = std::isfinite(error) ? std::abs(error) : 1e300;
        squares += error * error;
    }
    char text[160];
    std::snprintf(text, sizeof(text), "\"%s\": {\"rmse\": %.4g, \"p99\": %.4g, \"largest\": %.4g}",
                  name, std::sqrt(squares / static_cast<double>(errors.size())),
                  quantile(errors, 0.99), *std::max_element(errors.begin(), errors.end()));
    return text;
}

// The summaries as JSON. Prices and vegas are divided by spot * exp(-yield * maturity), and
// deltas by exp(-yield * maturity).
[[nodiscard]] inline std::string error_summaries(
    const std::span<const dp::fast::Contract> contracts,
    const std::span<const dp::fast::Greeks> results,
    const std::span<const dp::fast::Greeks> expected, const bool with_greeks = true) {
    std::vector<double> price;
    std::vector<double> delta;
    std::vector<double> vega;
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const auto& input = contracts[index].input;
        const double carry = std::exp(-input.dividend_yield * input.maturity);
        price.push_back((results[index].price - expected[index].price) / (input.spot * carry));
        delta.push_back((results[index].delta - expected[index].delta) / carry);
        vega.push_back((results[index].vega - expected[index].vega) / (input.spot * carry));
    }
    return summary("price_error", price) +
           (with_greeks ? ", " + summary("delta_error", delta) + ", " + summary("vega_error", vega)
                        : "");
}
