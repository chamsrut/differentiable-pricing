#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

#include "dividend_dates.hpp"
#include "dp/fast/dividends.hpp"

// From a value in units of the spot to a price with all Greeks.
namespace dp::fast {

template <bool greeks>
using Quote = std::conditional_t<greeks, AllGreeks, double>;

// What a formula returns, in units of the spot.
template <bool greeks>
struct OptionValue {
    double value;
    SpotNumber<greeks, float> parts;  // with all derivatives, if there are Greeks
    // How the value changes per year because the boundary does. The rest of theta follows from the
    // other Greeks.
    float by_date{};
};

template <bool greeks>
[[nodiscard]] inline Quote<greeks> exercised_put(const double spot, const double strike) {
    if constexpr (greeks) {
        return {strike - spot, -1.0, 0.0, 0.0, 0.0, 0.0};
    } else {
        return strike - spot;
    }
}

// How task 10C judges a price and its Greeks: in units of the spot, with gamma for a move of 1%,
// theta for a day, and rho for a percentage point. In the order of AllGreeks.
[[nodiscard]] inline std::array<double, 6> as_judged(const AllGreeks& all, const double spot) {
    return {all.price / spot,           all.delta,
            0.01 * spot * all.gamma,    all.vega / spot,
            all.theta / (365.0 * spot), 0.01 * all.rho / spot};
}

// Falls from one to zero while x rises from zero to one. Its first two derivatives have no jumps.
template <class T>
[[nodiscard]] inline T smooth_fall(const T& x) {
    if (jet::value(x) <= 0.0F) {
        return as<T>(1.0F);
    }
    if (jet::value(x) >= 1.0F) {
        return T{};
    }
    const T left = 1.0F - x;
    return (left * left) * (left * (1.0F + x * (3.0F + 6.0F * x)));
}

// --- The error at today's boundary ---------------------------------------------------------------
//
// At today's boundary, holding a put is worth what exercising it pays. So the pricer can measure
// its own error there. It scales what exercise before the first ex-date earns, so that the error
// is gone. Above the boundary, this part of the price is convex in the spot, and so is any multiple
// of it. The scale goes back to one at `scaling_ends` standard deviations of the stock until
// expiry, or at `scaling_ends_by_ex_date` standard deviations until the first ex-date, if that is
// closer. This can still bend the price a little. The rest of the price stays the same.

inline constexpr float scaling_ends = 0.7F;
inline constexpr float scaling_ends_by_ex_date = 2.0F;
inline constexpr float most_scale = 3.0F;

struct ScalingReach {
    // `first_ex_date` is zero if there is none.
    ScalingReach(const float volatility_, const float maturity, const float first_ex_date)
        : volatility(volatility_) {
        const float by_expiry = scaling_ends * scaling_ends * maturity;
        const float by_ex_date = scaling_ends_by_ex_date * scaling_ends_by_ex_date * first_ex_date;
        const bool earlier = first_ex_date > 0.0F && by_ex_date < by_expiry;
        time = earlier ? first_ex_date : maturity;
        width = volatility * std::sqrt(earlier ? by_ex_date : by_expiry);
    }

    // The scale at today's spot. `log_boundary` is in units of the spot. The scale at the boundary
    // is one less `excess`.
    template <bool greeks>
    [[nodiscard]] DatedSpotNumber<greeks, float> scale(
        const DatedNumber<greeks, float>& log_boundary,
        const DatedNumber<greeks, float>& excess) const {
        auto distance = as<DatedSpotNumber<greeks, float>>(-1.0F * log_boundary);
        DatedNumber<greeks, float> per_width{};
        value_in(per_width) = 1.0F / width;
        if constexpr (greeks) {
            distance.spot[0] = 1.0F;
            per_width.others[1] = -per_width.value / volatility;
            per_width.others[date_input] = 0.5F * per_width.value / time;
        }
        return 1.0F - excess * smooth_fall(DatedSpotNumber<greeks, float>(distance * per_width));
    }

    float volatility;
    float time;   // until expiry, or until the first ex-date
    float width;  // in ln(spot)
};

// --- A price and all Greeks ----------------------------------------------------------------------

// Theta of a held put, in units of the spot. The Black-Scholes equation gives it for a boundary
// that stays the same from day to day.
[[nodiscard]] inline double theta_of(const ExpiryTerms& terms, const double volatility,
                                     const OptionValue<true>& held) {
    const double delta = held.parts.spot[0];
    const double gamma = held.parts.spot[1] - held.parts.spot[0];  // times the spot
    return terms.rate * held.value - (terms.rate - terms.borrow) * delta -
           0.5 * volatility * volatility * gamma + held.by_date;
}

// How a value changes from day to day, per year, as long as nobody exercises. This is the
// Black-Scholes equation.
[[nodiscard]] inline float without_exercise(const DividendDates<true>& dates,
                                            const float volatility,
                                            const DatedSpotNumber<true, float>& x) {
    return dates.rate.value * x.value - dates.growth.value * x.spot[0] -
           0.5F * volatility * volatility * (x.spot[1] - x.spot[0]);
}

// Adds something that a put is also worth. With Greeks, its derivative in today's date is complete.
template <bool greeks>
inline void add_dated(OptionValue<greeks>& sum, const DatedSpotNumber<greeks, float>& more,
                      const DividendDates<greeks>& dates, const float volatility) {
    sum.value += static_cast<double>(jet::value(more));
    if constexpr (greeks) {
        sum.parts = sum.parts + undated(more);
        sum.by_date += more.others[date_input] - without_exercise(dates, volatility, more);
    }
}

// In the units of `spot`.
template <bool greeks>
[[nodiscard]] inline Quote<greeks> quote_of(const ExpiryTerms& terms, const double spot,
                                            const double volatility,
                                            const OptionValue<greeks>& held) {
    if constexpr (greeks) {
        const auto& [value, slopes, others] = held.parts;
        const double delta = slopes[0];
        const double gamma = slopes[1] - slopes[0];  // times the spot
        return {spot * held.value,
                delta,
                gamma / spot,
                spot * others[1],
                spot * theta_of(terms, volatility, held),
                spot * others[0]};
    } else {
        return spot * held.value;
    }
}

}  // namespace dp::fast
