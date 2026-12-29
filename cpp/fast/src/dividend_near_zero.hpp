#pragma once

#include <cstddef>

#include "dividend_european.hpp"

// Two small parts of a put that matter only if the stock can lose almost all of its value before a
// dividend is paid.
//
// A stock that is worth less than its dividend falls to zero on the ex-date. The other formulas let
// it fall below zero, and `below_zero` is what the put gets too much for that.
//
// Shortly before an ex-date, nobody exercises in the other formulas, because the dividend is worth
// more than the interest. But a stock cannot lose more than its value. If that is less than about
// the dividend, exercise pays, and `nearly_worthless` is what it earns.
namespace dp::fast {

// A put with the last dividend as its strike, which expires with it. All amounts are in units of
// the spot.
template <bool greeks>
[[nodiscard]] inline SpotNumber<greeks, float> below_zero(const ExpiryTerms& terms,
                                                          const Volatility<greeks>& volatility,
                                                          const double per_spot) {
    const dp::CashDividend& last = terms.dividends.back();
    const ExpiryTerms before{terms.rate, terms.borrow, last.ex_time,
                             terms.dividends.first(terms.dividends.size() - 1U)};
    const DividendDates<greeks> dates(before, per_spot);
    typename DividendDates<greeks>::AtExpiry groups{};
    if (dates.count > 0U) {
        groups = dates.at_expiry();
    }
    const double strike = last.amount * per_spot;
    const OptionValue<greeks> put =
        european_put<greeks>(dates, groups, before, volatility, strike, logarithm(strike));
    // From there to expiry, the stock pays its borrow cost.
    const auto carry =
        static_cast<float>(exponential(-terms.borrow * (terms.maturity - last.ex_time)));
    if constexpr (greeks) {
        return carry * put.parts;
    } else {
        return carry * static_cast<float>(put.value);
    }
}

// The time before an ex-date in which only a nearly worthless stock is exercised.
template <bool greeks>
struct BeforeExDate {
    float ex_date;
    float amount;  // the dividend, in units of the spot
    RateNumber<greeks, float> length;
};

// What exercise earns at sixteen points of that time, for one option. `node` lies between 0 and 1.
template <bool Cost, bool greeks, class Amount, std::size_t Groups>
[[nodiscard]] inline SpotNumber<greeks, Wide> nearly_worthless(
    const Option<greeks>& option, const Earlier<greeks, Amount, Groups>& earlier,
    const BeforeExDate<greeks>& at, const Wide node, const Wide weight) {
    using Rated = RateNumber<greeks, Wide>;
    using Vector = Number<greeks, Wide>;
    // The time from the point to the ex-date. It is not zero, even if the ex-dates of two dividends
    // are so close that they are the same number here.
    const Rated left = at_least(Rated(at.length * node), all<Wide>(1e-9));
    const Rated discount = quick_exponential(Rated(-(option.rate * left)));
    const Rated carry = quick_exponential(Rated(-(option.borrow * left)));
    // Exercise gives up a call on the stock with the dividend as its strike, and saves the
    // interest. Here is what waiting earns in units of the dividend, if the stock is worth y
    // dividends.
    const float per_amount = 1.0F / at.amount;
    const Rated interest = decay(Rated(option.rate * left)) * (option.strike * per_amount);
    const Vector deviation = option.volatility.times(square_root(left));
    const Vector per_deviation = reciprocal(deviation);
    const Vector drift = option.growth * left * per_deviation + 0.5F * deviation;
    const auto wait_at = [&](const Wide y, const auto& interest_, const auto& discount_,
                             const auto& carry_, const auto& per_, const auto& drift_,
                             const auto& deviation_) {
        const auto upper = quick_logarithm(y) * per_ + drift_;
        return (interest_ - y) + (y * carry_ * cumulative(upper) -
                                  discount_ * cumulative(decltype(upper)(upper - deviation_)));
    };
    // Newton's method comes from below, where the function is convex, and never goes too far.
    Wide y = jet::value(interest);
    const auto slope_at = [&](const Wide x) {
        return jet::value(carry) * cumulative(Wide(quick_logarithm(x) * jet::value(per_deviation) +
                                                   jet::value(drift))) -
               1.0F;
    };
    for (int step = 0; step < 10; ++step) {
        const Wide value =
            wait_at(y, jet::value(interest), jet::value(discount), jet::value(carry),
                    jet::value(per_deviation), jet::value(drift), jet::value(deviation));
        y = maximum(y - value * reciprocal(minimum(slope_at(y), all<Wide>(-1e-4))), y);
    }
    Vector log_level = as<Vector>(quick_logarithm(Wide(y * at.amount)));
    if constexpr (greeks) {
        // How the level moves with the inputs.
        const Vector value = wait_at(y, interest, discount, carry, per_deviation, drift, deviation);
        const Wide per_slope = -reciprocal(minimum(slope_at(y), all<Wide>(-1e-4)) * y);
        jet::each<greek_inputs>(
            [&](const auto i) { log_level.others[i] = value.others[i] * per_slope; });
    }
    return earned<Cost>(option, earlier, Rated(at.ex_date - left), log_level,
                        Rated(at.length * weight));
}

}  // namespace dp::fast
