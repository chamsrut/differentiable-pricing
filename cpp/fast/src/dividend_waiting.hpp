#pragma once

#include <cmath>
#include <optional>

#include "dividend_dates.hpp"
#include "dividend_quote.hpp"
#include "numbers.hpp"
#include "quick_math.hpp"
#include "wide_math.hpp"

// What a put is worth if nobody exercises it before the first ex-date.
//
// Far in the money, the best plan is often to wait for the dividend and to exercise right after it.
// With t for the time until then, this plan is worth
//     (strike + dividend) exp(-r t) - spot exp(-q t).
// The put is worth a little more, because holding it may still be better on that day. This extra
// value is exp(-r t) E[h(y)]. Here, y is the stock right before the ex-date, and h(y) is how much
// more the put is worth right after it than exercise pays. If B is the boundary right after the
// ex-date, h is zero up to Y = B + dividend. Above that,
//     h(y) = (r strike - q B) / sigma^2 (Y / B)^2 z^2 exp(c z)  with  z = ln(y / Y)
// has the right second derivative at Y and, with the right c, also the right third one. Both follow
// from the Black-Scholes equation and from how fast the boundary moves. Because y is lognormal,
// the extra value has a closed form.
//
// It is accurate where the extra value is small. The integrals of the pricer are not: every error
// of the boundary changes them, even where the exact price hardly depends on the boundary. That
// was enough for prices that fall while the volatility rises. So the smaller the extra value is,
// the closer the pricer has to stay to the closed form.
namespace dp::fast {

// The first ex-date, in units of the spot, and the boundary right after it.
template <bool greeks>
struct FirstExDate {
    using Scalar = Number<greeks, float>;
    double time;
    double strike;
    double dividend;
    Scalar boundary;  // in units of the strike
    Scalar level;     // ln(boundary + dividend)
    Scalar slope;     // how fast the log of the boundary rises, per year
};

// The pricer may differ from the closed form by `waiting_doubt` of the extra value, which is more
// than the usual error of the closed form. The larger the extra value, the less this limit means:
// at `waiting_scale`, the pricer may differ by the extra value itself. That is the largest error
// that task 10C allows. The closed form gets inaccurate if the extra value is large. So the more of
// it the pricer finds, the less the correction counts. At `most_waiting`, it ends.
inline constexpr float waiting_doubt = 0.2F;
inline constexpr float waiting_scale = 1e-4F;  // in units of the strike
inline constexpr float most_waiting = 4e-3F;   // in units of the strike

// E[(Z - x)^2] over the normal numbers Z above x, divided by the density at x. For an x of at least
// zero. The value was fitted to the exact one. Its relative error is below 1e-4.
template <class T>
[[nodiscard]] inline T mean_square_above(const T& x) {
    const float v = jet::value(x);
    const float t = 1.0F / (1.0F + 0.36F * v);
    const float square = t * t;
    const float f = square * t *
                    ((0.0933390012F + t * 0.27802472F) +
                     square * ((0.525229741F + t * 0.261697396F) +
                               square * ((1.57306624F - t * 2.26368641F) + square * 0.785710901F)));
    // The mean of Z - x and the chance of such a Z, also divided by the density.
    const float per = 1.0F / (1.0F + v * v);
    const float mean = (1.0F - v * f) * per;
    const float chance = (f + v) * per;
    const float first = v * f - 2.0F * mean;
    return jet::chain(x, f, first, f + v * first - 2.0F * (v * mean - chance));
}

// exp(x) for one number, at most about one.
template <class T>
[[nodiscard]] inline T one_exponential(const T& x) {
    const float f = falling_exponential(Wide{} + jet::value(x))[0];
    return jet::chain(x, f, f, f);
}

// The closed form of the extra value, in units of the spot.
template <bool greeks>
struct WaitingExtra {
    DatedSpotNumber<greeks, float> value;
    DatedSpotNumber<greeks, float> doubt;  // how far the pricer may differ from it, as a share
    DatedSpotNumber<greeks, float> trust;  // from one down to zero, where it gets too inaccurate
};

// Nothing if the closed form would be too inaccurate, whatever the pricer finds.
template <bool greeks>
[[nodiscard]] inline std::optional<WaitingExtra<greeks>> waiting_extra(
    const FirstExDate<greeks>& date, const DividendDates<greeks>& dates, const float volatility) {
    using Scalar = DatedNumber<greeks, float>;
    using SpotScalar = DatedSpotNumber<greeks, float>;
    Scalar sigma{};
    Scalar time{};
    value_in(sigma) = volatility;
    value_in(time) = static_cast<float>(date.time);
    if constexpr (greeks) {
        sigma.others[1] = 1.0F;
        time.others[date_input] = -1.0F;
    }

    // What the strike earns at the boundary, per year and per unit of the strike.
    const auto interest = dates.rate - dates.borrow * date.boundary;
    // Y / B in the formula for h, and its c.
    const auto wider =
        1.0F + static_cast<float>(date.dividend / date.strike) * reciprocal(date.boundary);
    // Only made-up weights lead to a boundary far below the dividend.
    if (!(jet::value(wider) < 100.0F)) {
        return std::nullopt;
    }
    const auto per_variance = reciprocal(Scalar(sigma * sigma));
    const auto c = 1.0F + wider * (2.0F / 3.0F) *
                              ((date.slope - dates.growth) * per_variance - 1.0F -
                               0.5F * dates.borrow * date.boundary * reciprocal(interest));

    // With m for how far Y is above the middle of ln(y), in standard deviations, h needs the mean
    // of (Z - m)^2 exp(shift (Z - m)) over the normal numbers Z above m. That is the mean of
    // (Z - x)^2 over those above x = m - shift, times exp(shift (shift / 2 - m)).
    const Scalar deviation = sigma * square_root(time);
    const Scalar shift = c * deviation;
    auto above = as<SpotScalar>(date.level - dates.growth * time);
    if constexpr (greeks) {
        above.spot[0] = -1.0F;
    }
    const SpotScalar m = above * reciprocal(deviation) + 0.5F * deviation;
    const SpotScalar x = m - shift;

    // About the mean of c z. The closer it is to one, the more the terms matter that h leaves out.
    const SpotScalar root = square_root(SpotScalar(x * x + 12.0F));
    const SpotScalar mean = jet::value(x) > 0.0F ? 6.0F * shift * reciprocal(SpotScalar(root + x))
                                                 : 0.5F * shift * (root - x);
    const SpotScalar square = mean * mean;
    if (!(jet::value(square) < 0.9F)) {
        return std::nullopt;
    }

    const auto scale = static_cast<float>(date.strike) * time * interest * wider * wider;
    const auto discount = dates.rate * time;
    const SpotScalar density = 0.39894228F * one_exponential(SpotScalar(-0.5F * m * m - discount));
    WaitingExtra<greeks> result;
    const SpotScalar left = 1.0F - square;
    result.doubt = waiting_doubt * reciprocal(SpotScalar(left * left));
    result.trust = smooth_fall(SpotScalar((square - 0.3F) * (1.0F / 0.6F)));
    if (jet::value(x) >= 0.0F) {
        result.value = scale * density * mean_square_above(x);
    } else {
        // Over all normal numbers, the mean of (Z - x)^2 is 1 + x^2.
        const SpotScalar all = one_exponential(SpotScalar(shift * (0.5F * shift - m) - discount));
        result.value =
            scale * (all * (1.0F + x * x) - density * mean_square_above(SpotScalar(-1.0F * x)));
    }
    return result;
}

// How a value changes from day to day, per year, as long as nobody exercises. This is the
// Black-Scholes equation.
[[nodiscard]] inline float without_exercise(const DividendDates<true>& dates,
                                            const double volatility,
                                            const DatedSpotNumber<true, float>& x) {
    const auto variance = static_cast<float>(volatility * volatility);
    return dates.rate.value * x.value - dates.growth.value * x.spot[0] -
           0.5F * variance * (x.spot[1] - x.spot[0]);
}

// Corrects what a put is worth that nobody exercises before the first ex-date. Returns whether the
// closed form counts.
template <bool greeks>
inline bool correct_waiting(OptionValue<greeks>& waiting, const FirstExDate<greeks>& date,
                            const DividendDates<greeks>& dates, const ExpiryTerms& terms,
                            const double volatility) {
    const double paid = date.strike + date.dividend;
    const double interest = terms.rate * date.time;
    const double cost = terms.borrow * date.time;
    // The plan is worth less than this, so most puts need no exponential function here.
    const double more_than_plan = paid * (1.0 - interest * (1.0 - interest)) - (1.0 - cost);
    if (waiting.value - more_than_plan > most_waiting * date.strike) {
        return false;
    }
    const Vd discounts = quick_exponential(Vd{-interest, -cost});
    const double plan = paid * discounts[0] - discounts[1];
    if (waiting.value - plan > most_waiting * date.strike) {
        return false;
    }
    const auto known = waiting_extra(date, dates, static_cast<float>(volatility));
    if (!known) {
        return false;
    }

    // The extra value that the pricer finds.
    using Value = DatedSpotNumber<greeks, float>;
    Value found{};
    value_in(found) = static_cast<float>(waiting.value - plan);
    if constexpr (greeks) {
        const auto stock = static_cast<float>(discounts[1]);
        found.spot = {waiting.parts.spot[0] + stock, waiting.parts.spot[1] + stock};
        found.others[0] =
            waiting.parts.others[0] + static_cast<float>(date.time * paid * discounts[0]);
        found.others[1] = waiting.parts.others[1];
        found.others[date_input] = without_exercise(dates, volatility, found);
    }

    // If the pricer and the closed form differ by more than the limit, the difference counts less
    // and less.
    const Value& closed = known->value;
    const auto strike = static_cast<float>(date.strike);
    Value limited{};
    if (jet::value(closed) > 1e-10F * strike) {
        const Value difference = found - closed;
        const Value limit = closed * (known->doubt + closed * (1.0F / (waiting_scale * strike)));
        limited = closed;
        if (std::abs(jet::value(difference)) < 1e4F * jet::value(limit)) {
            const Value ratio = difference * reciprocal(limit);
            limited = closed + difference * reciprocal(Value(1.0F + ratio * ratio));
        }
    }
    const Value large = found * (1.0F / (most_waiting * strike));
    const Value share = known->trust * smooth_fall(Value((large - 0.125F) * (1.0F / 0.875F)));
    const Value corrected = found + share * (limited - found);
    waiting.value = plan + static_cast<double>(jet::value(corrected));
    if constexpr (greeks) {
        waiting.parts = waiting.parts + undated(corrected - found);
        waiting.by_date +=
            corrected.others[date_input] - without_exercise(dates, volatility, corrected);
    }
    return true;
}

}  // namespace dp::fast
