#pragma once

#include <cstddef>

#include "dividend_formula.hpp"
#include "dividend_quote.hpp"
#include "quick_math.hpp"

// European puts on a stock with cash dividends.
//
// The put pays the strike, plus the dividends as they have grown, less the stock without dividends,
// if that is positive. Measured in that stock, the strike and the dividends are lognormal. So this
// is an option on a sum of positive numbers. A single normal number y decides whether it pays. A
// second term adds what the variance is worth that y does not explain.
namespace dp::fast {

// --- One put -------------------------------------------------------------------------------------

namespace detail {

// For each pair of groups, mean times mean times (exp(covariance) - 1), where the covariance is
// what y does not explain. The strike counts as a fourth group. Different ones count twice. `drift`
// holds the variance times the date of each group, and behind these, that of the group with itself.
template <class Means, class V>
[[nodiscard]] inline Means unexplained(const Means& means, const V& k, const V& drift) {
    constexpr WideBits earlier{0, 1, 2, 3, 0, 0, 0, 1, 1, 2, 4, 4, 4, 4, 4, 4};
    constexpr WideBits later{0, 1, 2, 3, 1, 2, 3, 2, 3, 3, 4, 4, 4, 4, 4, 4};
    constexpr WideBits both{4, 5, 6, 3, 0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 3, 3};
    constexpr Wide often{1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0};
    const V x = take(drift, both) - take(k, earlier) * take(k, later);
    return (often * take(means, earlier)) *
           (take(means, later) * (x * (x * (x * 0.16666667F + 0.5F) + 1.0F)));
}

}  // namespace detail

// `strike` and its logarithm are in units of the spot. Without dividends, `groups` is not used.
template <bool greeks>
[[nodiscard]] inline OptionValue<greeks> european_put(
    const DividendDates<greeks>& dates, const typename DividendDates<greeks>::AtExpiry& groups,
    const ExpiryTerms& terms, const Volatility<greeks>& volatility, const double strike,
    const double log_strike) {
    using Rated = RateNumber<greeks, Wide>;
    using Vector = Number<greeks, Wide>;
    using SpotVector = SpotNumber<greeks, Wide>;
    using SpotScalar = SpotNumber<greeks, float>;

    // Place i belongs to dividend i, place `count` to the strike, and the next one to the stock.
    const std::size_t count = dates.count;
    const WideBits is_strike = all_places == static_cast<std::int32_t>(count);
    const auto or_strike = [&]<class T>(const T& dividends, const T& of_strike) {
        return part_by_part(dividends, of_strike,
                            [&](const Wide x, const Wide y) { return Wide(is_strike ? y : x); });
    };
    const double growth = (terms.rate - terms.borrow) * terms.maturity;
    const Vd discounts = quick_exponential(Vd{-growth, -terms.borrow * terms.maturity});
    const double discounted = strike * discounts[0];
    Rated own_amount = as<Rated>(static_cast<float>(discounted));
    if constexpr (greeks) {
        own_amount.others[0] = -dates.maturity * own_amount.value;
    }

    Rated amount{};
    Vector k{};
    Vector k_of_strike;
    Vector group_k;
    Vector group_drift;
    Rated group_amount;
    if (count == 0U) {
        k_of_strike = volatility.times(Wide{} + std::sqrt(dates.maturity));
        if constexpr (greeks) {
            amount = or_strike(Rated{}, own_amount);
            k = or_strike(Vector{}, k_of_strike);
        }
    } else {
        const Rated per_strike = reciprocal(own_amount);
        const Rated paid_by = dates.paid + dates.value;
        const Rated dates_by = dates.dates + dates.value * dates.to;
        const Rated overlap =
            dates.to + (dates_by + dates.to * (dates.all_paid - paid_by)) * per_strike;
        const Rated own = dates.maturity + dates.all_dates * per_strike;
        const Vector per_root = volatility.times(
            reciprocal_root(Rated(own + total(Rated(dates.value * overlap)) * per_strike)));
        k_of_strike = own * per_root;
        amount = or_strike(dates.value, own_amount);
        // What does not matter gets a k of zero, like the stock.
        k = or_strike(Vector(overlap * per_root), k_of_strike);
        k = part_by_part(k, [&](const Wide part) { return only(jet::value(amount) > 0.0F, part); });

        // The strike comes behind three groups.
        const auto fourth = []<class T>(const T& three, const T& strike_) {
            constexpr WideBits places{0, 1, 2, 16, 4, 5, 6, 16, 16, 16, 16, 16, 16, 16, 16, 16};
            return part_by_part(three, strike_,
                                [&](const Wide x, const Wide y) { return take(x, y, places); });
        };
        group_amount = fourth(groups.value, own_amount);
        group_k =
            fourth(Vector((groups.date + groups.overlap * per_strike) * per_root), k_of_strike);
        // Behind the groups comes the time that each of them has in common with itself.
        const Rated date_and_own =
            part_by_part(groups.date, groups.own, [](const Wide date, const Wide own_date) {
                constexpr WideBits places{0, 1, 2, 3, 16, 17, 18, 3, 3, 3, 3, 3, 3, 3, 3, 3};
                return take(date, own_date, places);
            });
        const auto variance = [&](const Rated& time) {
            return volatility.times(volatility.times(time));
        };
        group_drift = fourth(variance(date_and_own), variance(as<Rated>(dates.maturity)));
    }

    // y is where the strike and the dividends are worth as much as the stock. First for the strike
    // alone, then with a step of Halley's method.
    const Wide amounts = jet::value(amount);
    const Wide own_k = jet::value(k);
    const auto means_at = [&](const float y) {
        return Wide(amounts * falling_exponential(own_k * (own_k * -0.5F - y)));
    };
    const float k_of_own = jet::value(k_of_strike)[0];
    float y = static_cast<float>(log_strike - growth) / k_of_own - 0.5F * k_of_own;
    if (count > 0U) {
        const Wide means = means_at(y);
        const Wide weighted = means * own_k;
        const Wide s =
            sums_of_eight({means, weighted, weighted * own_k, means, means, means, means, means});
        const float per_total = 1.0F / s[0];
        const float first = s[1] * per_total;
        const float second = s[2] * per_total;
        const float missing = -quick_logarithm(Wide{} + per_total)[0];
        y += missing * first / (first * first + 0.5F * missing * (second - first * first));
    }
    const Normal<Vd> own =
        quick_normal(Vd{static_cast<double>(k_of_own), 0.0} + static_cast<double>(y));
    double unscaled = discounted * own.cdf[0] - own.cdf[1];

    SpotVector root = as<SpotVector>(y);
    if constexpr (greeks) {
        // How y moves with everything in its equation, whose terms sum to the spot.
        const Wide means = means_at(y);
        const Wide weighted = means * k.value;
        const Wide per_amount = means * reciprocal(maximum(amount.value, all<Wide>(empty)));
        const Wide s =
            sums_of_eight({weighted, weighted * k.value,
                           per_amount * amount.others[0] - means * (k.value + y) * k.others[0],
                           -(means * (k.value + y) * k.others[1]), means, means, means, means});
        const float per = 1.0F / s[0];
        root.spot[0] = Wide{} - per;
        root.spot[1] = Wide{} + (s[1] * per * per - 1.0F) * per;
        root.others = {Wide{} + s[2] * per, Wide{} + s[3] * per};
    }
    SpotVector chance{};
    if (greeks || count > 0U) {
        chance = cumulative(SpotVector(root + k));
    }
    OptionValue<greeks> result{};
    SpotScalar extra{};
    if (count > 0U) {
        const SpotVector means =
            group_amount * falling_exponential(SpotVector(group_k * (group_k * -0.5F - root)));
        const auto spread = total(detail::unexplained(means, group_k, group_drift));
        const auto slope = total(SpotVector(means * group_k * Wide{1, 1, 1, 1}));
        const auto at_root = at_place(density(root), 0U);
        extra = 0.5F * at_root * spread * reciprocal(slope);
        unscaled += static_cast<double>(sum(jet::value(dates.value) * jet::value(chance)) +
                                        jet::value(extra));
    }
    result.value = discounts[1] * unscaled;
    if constexpr (greeks) {
        // The stock counts against the strike and the dividends.
        const SpotScalar stock = unit_spot<true>();
        SpotVector amounts_and_stock = as<SpotVector>(amount);
        const WideBits is_stock = all_places == static_cast<std::int32_t>(count + 1U);
        amounts_and_stock.value -= only(is_stock, Wide{} + stock.value);
        amounts_and_stock.spot = {-only(is_stock, Wide{} + stock.spot[0]),
                                  -only(is_stock, Wide{} + stock.spot[1])};
        result.parts = static_cast<float>(discounts[1]) *
                       (total(SpotVector(amounts_and_stock * chance)) + extra);
    }
    return result;
}

}  // namespace dp::fast
