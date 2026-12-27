#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "dp/fast/boundary.hpp"
#include "single.hpp"

// The numbers that a small network or a table gets to know about a put, instead of its rate, yield,
// and volatility. A boundary changes smoothly with them.
namespace dp::fast {

using Inputs = std::array<float, elements<Vs>>;  // the first four count

[[nodiscard]] inline Vs four(const double first, const double second, const double third,
                             const double fourth, const float others) {
    return Vs{static_cast<float>(first),
              static_cast<float>(second),
              static_cast<float>(third),
              static_cast<float>(fourth),
              others,
              others,
              others,
              others};
}

// exp(|asinh(x)|)
[[nodiscard]] inline double asinh_factor(const double x) {
    return std::abs(x) + square_root(x * x + 1.0);
}

// With a = rate / deviation, b = yield / deviation, and m = max(-b, 0), these are ln(0.01 + a + m),
// asinh(sharpness * (b - a) / ((a + m + 0.001) * deviation)), ln(0.01 + a), and
// ln(0.02 + deviation). The sharper the second one, the more it tells apart yields close to the
// rate. The networks use a sharpness of one.
//
// After these four come the logarithms of two more numbers. They share the vector, so they take
// almost no time.
[[nodiscard]] inline Vs boundary_inputs(const Scaled& put, const double sharpness = 1.0,
                                        const double fifth = 1.0, const double sixth = 1.0) {
    const double a = put.rate * put.per_deviation;
    const double b = put.yield * put.per_deviation;
    const double carry = b < 0.0 ? a - b : a;
    const double x = std::clamp((b - a) / ((carry + 0.001) * put.deviation), -200.0, 30.0);
    Vs numbers =
        four(0.01 + carry, asinh_factor(sharpness * x), 0.01 + a, 0.02 + put.deviation, 1.0F);
    numbers[4] = static_cast<float>(fifth);
    numbers[5] = static_cast<float>(sixth);
    return logarithm(numbers) * four(1.0, x < 0.0 ? -1.0 : 1.0, 1.0, 1.0, 1.0F);
}

}  // namespace dp::fast
