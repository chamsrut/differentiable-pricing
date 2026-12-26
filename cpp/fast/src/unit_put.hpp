#pragma once

#include <stdexcept>

#include "dp/fast/contract.hpp"
#include "dp/fast/math.hpp"

namespace dp::fast {

// Every contract is priced as a put with a strike of one. A call becomes one by swapping spot with
// strike and rate with yield: C(S, K, r, q) = P(K, S, q, r).
struct UnitPut {
    double spot;
    double maturity;
    double rate;
    double yield;
    double volatility;
};

[[nodiscard]] inline UnitPut unit_put(const Contract& contract) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    if (!(spot > 0.0 && strike > 0.0 && maturity > 0.0 && volatility > 0.0)) {
        throw std::invalid_argument("spot, strike, maturity, and volatility must be positive");
    }
    const UnitPut put = contract.type == dp::OptionType::put
                            ? UnitPut{spot / strike, maturity, rate, yield, volatility}
                            : UnitPut{strike / spot, maturity, yield, rate, volatility};
    if (put.rate < 0.0 && put.yield < put.rate) {
        throw std::invalid_argument("contracts with two exercise boundaries are not supported");
    }
    return put;
}

// The unit put's price is this many units of the contract's currency.
[[nodiscard]] inline double unit_value(const Contract& contract) {
    return contract.type == dp::OptionType::put ? contract.input.strike : contract.input.spot;
}

// Turns the price, the slope in spot, and the vega of the unit put into those of the contract.
[[nodiscard]] inline Greeks from_unit_put(const Contract& contract, const Greeks& put) {
    const double value = unit_value(contract);
    const double delta = contract.type == dp::OptionType::put
                             ? put.delta
                             : put.price - contract.input.strike / contract.input.spot * put.delta;
    return {value * put.price, delta, value * put.vega};
}

// Waiting costs nothing unless one of these holds. Otherwise the price is the European one.
[[nodiscard]] inline bool may_exercise_early(const UnitPut& put) {
    return put.rate > 0.0 || (put.rate == 0.0 && put.yield < 0.0);
}

[[nodiscard]] inline Greeks european(const UnitPut& put) {
    const double root = square_root(put.maturity);
    const double deviation = put.volatility * root;
    const double d1 =
        (logarithm(put.spot) + (put.rate - put.yield) * put.maturity) / deviation + 0.5 * deviation;
    const auto [tail, density] = normal(-d1);
    const double carry = exponential(-put.yield * put.maturity);
    const double exercised = normal(deviation - d1).cdf;
    return {exponential(-put.rate * put.maturity) * exercised - put.spot * carry * tail,
            -carry * tail, put.spot * carry * density * root};
}

// The exercise boundary just before expiry.
template <class V>
[[nodiscard]] V boundary_at_expiry(const V rate, const V yield) {
    return rate >= yield ? constant<V>(1.0) : rate / yield;
}

// Li's QD+ approximation of an American put with a strike of one ("Analytical approximations for
// the critical stock prices of American options", 2010). Works on one contract or on a vector.
template <class V>
class QdPlus {
   public:
    QdPlus(const V rate, const V yield, const V volatility, const V maturity)
        : rate_(rate),
          yield_(yield),
          deviation_(volatility * square_root(maturity)),
          per_deviation_(1.0 / deviation_),
          per_year_(1.0 / maturity),
          rate_discount_(exponential(V{} - rate * maturity)),
          yield_discount_(exponential(V{} - yield * maturity)),
          drift_((rate - yield) * maturity * per_deviation_) {
        const V per_variance = 1.0 / (volatility * volatility);
        const V omega = 2.0 * (rate - yield) * per_variance;
        const V half = 1.0 - omega;

        // rate / (1 - rate_discount), which tends to 1 / maturity for a rate of zero.
        const V z = rate * maturity;
        const V series = 1.0 + z * 0.5 + z * z * (1.0 / 12.0 - z * z * (1.0 / 720.0));
        const V accrual = (z > 0.01 ? z / (1.0 - rate_discount_) : series) * per_year_;

        const V root = square_root(half * half + 8.0 * accrual * per_variance);
        const V slope = 2.0 * accrual * accrual * per_variance / root;
        exponent_ = (half - root) * 0.5;
        alpha_ = -2.0 * per_variance / root;
        beta_ = alpha_ * rate_discount_ * (accrual - slope / root) - exponent_;
        curvature_ = 0.5 * alpha_ * rate_discount_ * slope;

        // The boundary falls from its value at expiry towards that of a put without expiry.
        const V perpetual = (half - square_root(half * half + 8.0 * rate * per_variance)) * 0.5;
        const V lowest = perpetual / (perpetual - 1.0);
        const V highest = boundary_at_expiry(rate, yield);
        const V range = highest - lowest;
        start_ = lowest + range * exponential(-2.0 * deviation_ * highest / range);
    }

    // The spot at and below which the put is exercised: Halley steps from a closed-form guess.
    [[nodiscard]] V boundary(const int steps) const {
        V spot = start_;
        for (int step = 0; step < steps; ++step) {
            const auto [d1, d2, held, density, gain, theta] = terms(spot);
            const V value = (1.0 - held) * spot - beta_ * gain + alpha_ * theta;
            const V charm = density * per_year_ * (0.5 * d2 - drift_) - yield_ * held;
            const V first =
                (1.0 - held) * (1.0 + beta_) + density * per_deviation_ + alpha_ * charm;
            const V colour = yield_ + per_year_ * (drift_ * d1 + 0.5 * (1.0 - d1 * d2));
            const V second = density * per_deviation_ / spot *
                             (1.0 - d1 * per_deviation_ + beta_ + alpha_ * colour);
            spot =
                maximum(spot - value * first / (first * first - 0.5 * value * second), spot * 0.05);
        }
        return spot;
    }

    // What the right to exercise early adds to the European price, above the boundary.
    [[nodiscard]] V premium(const V log_spot, const V boundary) const {
        const auto [d1, d2, held, density, gain, theta] = terms(boundary);
        const V c = alpha_ * theta / gain - beta_ - exponent_;
        const V distance = log_spot - logarithm(boundary);
        return gain * exponential(exponent_ * distance) /
               (1.0 - distance * (curvature_ * distance + c));
    }

   private:
    struct Terms {
        V d1;
        V d2;
        V held;     // discounted probability of holding the stock at expiry
        V density;  // discounted density of d1
        V gain;     // exercise value minus European price
        V theta;    // of the European price
    };

    [[nodiscard]] Terms terms(const V spot) const {
        const V d1 = logarithm(spot) * per_deviation_ + drift_ + 0.5 * deviation_;
        const V d2 = d1 - deviation_;
        const auto [tail, raw_density] = normal(V{} - d1);
        const V exercised = rate_discount_ * normal(V{} - d2).cdf;
        const V held = yield_discount_ * tail;
        const V density = yield_discount_ * raw_density;
        return {
            d1,
            d2,
            held,
            density,
            1.0 - spot - exercised + spot * held,
            rate_ * exercised - spot * (yield_ * held + 0.5 * deviation_ * per_year_ * density)};
    }

    V rate_;
    V yield_;
    V deviation_;
    V per_deviation_;
    V per_year_;
    V rate_discount_;
    V yield_discount_;
    V drift_;
    V exponent_;
    V alpha_;
    V beta_;
    V curvature_;
    V start_;
};

}  // namespace dp::fast
