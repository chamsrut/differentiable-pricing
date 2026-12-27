#pragma once

#include <algorithm>
#include <array>

#include "boundary_inputs.hpp"

// A start for the boundary that is nearly as good as two steps of QD+ and much faster.
namespace dp::fast {

// Seen in the right units, the boundaries of all puts are nearly one curve. With a time t left, let
// x be ln(strike / boundary) in standard deviations of t, and S that standard deviation. Let A and
// B be the interest and the dividends of t, also in standard deviations. Then
//
//     A - B exp(-S (x - c)) = F(k x),    F(x) = exp(-x^2 / 2) T(1 / (x + 0.2)).
//
// The left side is what waiting costs at the boundary, and F says at which x that is just worth it.
// T is a polynomial. For a short time t and no dividends, F is the same for every put, c does not
// matter, and k is one. In general both change a little with A, B, and S. Their constants and those
// of T were fitted once to the exact boundaries of 7,500 random puts, so that the rest is easy to
// learn for a small network.
//
// One step like that of Halley's method solves the equation. Its second derivative leaves out a
// small term. The step starts from the boundary at expiry or from the level that fits the cost of
// waiting, whichever is larger, with a smooth change between them.
class SharedCurve {
   public:
    // ALO does not need the inputs of a network, and gets the curve sooner without them.
    explicit SharedCurve(const Scaled& put, const bool with_inputs, const double sharpness = 1.0)
        : interest_(static_cast<float>(put.rate * put.per_deviation)),
          dividends_(static_cast<float>(put.yield * put.per_deviation)),
          deviation_(static_cast<float>(put.deviation)),
          per_deviation_(static_cast<float>(put.per_deviation)) {
        const double paid = std::max(put.yield, 0.0);
        const double net = (put.rate - put.yield) * put.per_deviation;
        const double cost = 0.5 * (net + square_root(net * net + paid * paid)) + 1e-9;
        growth_ = static_cast<float>(paid / cost);
        const double ratio = (paid + 1e-30) / (put.rate + 1e-12);
        if (with_inputs) {
            logarithms_ = boundary_inputs(put, sharpness, cost, ratio);
        } else {
            Vs numbers = all<Vs>(1.0);
            numbers[4] = static_cast<float>(cost);
            numbers[5] = static_cast<float>(ratio);
            logarithms_ = logarithm(numbers);
        }
    }

    // The first four entries are the inputs of a network. The two logarithms that the curve needs
    // share a vector with them.
    [[nodiscard]] Vs inputs() const { return logarithms_; }

    // The gaps at the times left whose square roots, as shares of the life, are `left`.
    [[nodiscard]] Vs gaps(const Vs left, const Vs per_left, const Vs log_left) const {
        const Vs interest = left * interest_;
        const Vs dividends = left * dividends_;
        const Vs deviation = left * deviation_;
        const Vs centre = (deviation * 0.1294F + 0.5055F) +
                          (interest * 0.3138F + dividends * (dividends * 0.0371F - 0.2876F));
        const Vs excess = deviation * ((deviation * 0.0199F + 0.0538F) +
                                       (interest * 0.0991F + dividends * 0.4683F));
        const Vs stretch = excess + 1.0F;

        // The level that fits the cost of waiting, by polynomials. Like the boundary at expiry, it
        // counts from the centre.
        const Vs growth = left * growth_;
        const Vs log_growth = growth * (growth + 6.0F) * reciprocal(growth * 4.0F + 6.0F);
        const Vs log_cost = minimum(
            maximum((log_left + logarithms_[4]) + log_growth, all<Vs>(-10.0)), all<Vs>(1.5));
        const Vs level =
            (0.5599F - log_cost * 0.3533F) + log_cost * log_cost * (log_cost * 0.0030F + 0.0285F);
        const Vs later = level * (1.0F - excess) - centre;
        const Vs above = per_left * (logarithms_[5] * per_deviation_) - later;
        const Vs share = minimum(maximum(above * (1.0F / 6.0F) + 0.5F, Vs{}), all<Vs>(1.0));
        const Vs start =
            (later + maximum(above - 3.0F, Vs{})) + share * share * (share * (6.0F - 3.0F * share));

        const Vs guess = start + centre;
        const Vs x = guess * stretch;
        const Vs w = reciprocal(x + 0.2F);
        const Vs square = w * w;
        constexpr std::array<float, 5> t{0.0571F, -0.1000F, 1.0268F, -0.5547F, 0.2057F};
        const Vs factor = (t[0] + w * t[1]) + square * ((t[2] + w * t[3]) + square * t[4]);
        const Vs change =
            square * ((t[1] + w * (2.0F * t[2])) + square * (3.0F * t[3] + w * (4.0F * t[4])));
        const Vs steepness = x * factor + change;
        const Vs density = exponential_in_range(maximum(x * x * -0.5F, all<Vs>(-87.0)));
        const Vs lost = dividends * exponential_in_range(-(deviation * start));
        const Vs value = (interest - lost) - density * factor;
        const Vs first = deviation * lost + stretch * density * steepness;
        const Vs second = -(deviation * deviation * lost) -
                          stretch * stretch * density * (x * (steepness + change) - factor);
        const Vs step =
            2.0F * value * first * reciprocal((2.0F * first * first - value * second) + 1e-36F);
        // The limit matters only for rates so close to zero that nobody would exercise early.
        return left * maximum(guess - step, guess * 0.5F);
    }

   private:
    float interest_;
    float dividends_;
    float deviation_;
    float per_deviation_;
    float growth_{};
    Vs logarithms_{};
};

}  // namespace dp::fast
