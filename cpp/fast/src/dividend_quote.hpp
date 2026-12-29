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

// --- The known error -----------------------------------------------------------------------------
//
// At today's boundary, holding a put is worth what exercising it pays. So the pricer can measure
// its own error there. It subtracts all of that at the boundary, less and less above it, and
// nothing from this many standard deviations on. The price, delta, and gamma have no jumps on the
// way.

inline constexpr float dividend_error_reach = 0.25F;

template <bool greeks>
struct KnownError {
    SpotNumber<greeks, float> value{};  // in units of the spot
    float by_date{};  // how it changes per year, if the error and the boundary stay the same
};

struct KnownErrorReach {
    KnownErrorReach(const float volatility_, const float maturity_)
        : volatility(volatility_),
          maturity(maturity_),
          width(dividend_error_reach * volatility_ * std::sqrt(maturity_)) {}

    // What to subtract. `log_boundary` is in units of the spot, and so is the error there.
    template <bool greeks>
    [[nodiscard]] KnownError<greeks> fade(const Number<greeks, float>& log_boundary,
                                          const Number<greeks, float>& error) const {
        SpotNumber<greeks, float> distance = as<SpotNumber<greeks, float>>(-1.0F * log_boundary);
        Number<greeks, float> per_width{};
        value_in(per_width) = 1.0F / width;
        if constexpr (greeks) {
            distance.spot[0] = 1.0F;
            per_width.others[1] = -per_width.value / volatility;
        }
        const auto h = distance * per_width;
        const auto left = 1.0F - h;
        const float at = jet::value(h);
        const float slope = -30.0F * at * at * jet::value(left) * jet::value(left);
        return {error * ((left * left) * (left * (1.0F + h * (3.0F + 6.0F * h)))),
                jet::value(error) * slope * at * 0.5F / maturity};
    }

    float volatility;
    float maturity;
    float width;  // in ln(spot)
};

// --- A price and all Greeks ----------------------------------------------------------------------

// In the units of `spot`. The Black-Scholes equation gives theta.
template <bool greeks>
[[nodiscard]] inline Quote<greeks> quote_of(const ExpiryTerms& terms, const double spot,
                                            const double volatility,
                                            const OptionValue<greeks>& held,
                                            const KnownError<greeks>& error = {}) {
    if constexpr (greeks) {
        const auto& [value, slopes, others] = held.parts;
        const double delta = slopes[0];
        const double gamma = slopes[1] - slopes[0];  // times the spot
        const double theta = terms.rate * held.value - (terms.rate - terms.borrow) * delta -
                             0.5 * volatility * volatility * gamma;
        const auto& known = error.value;
        return {spot * (held.value - known.value),
                delta - known.spot[0],
                (gamma - (known.spot[1] - known.spot[0])) / spot,
                spot * (others[1] - known.others[1]),
                spot * (theta - error.by_date),
                spot * (others[0] - known.others[0])};
    } else {
        return spot * (held.value - static_cast<double>(error.value));
    }
}

}  // namespace dp::fast
