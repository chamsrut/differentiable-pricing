#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "dividend_dates.hpp"
#include "dividend_quote.hpp"
#include "numbers.hpp"
#include "quick_math.hpp"
#include "wide_math.hpp"

// What a put is worth if nobody exercises it before the first ex-date.
//
// The formula gives that as the European price plus what exercise earns after the ex-date. With the
// boundary of a network, it is a little wrong. That matters most where the put should be worth
// exactly what exercise pays. Small errors there bend the price the wrong way, so that it is no
// longer convex in the spot.
//
// But the same formula also gives the price F(x) right after the ex-date, if the stock then costs
// x. With b for the boundary at that time, gain(x) = strike - x - F(x) should be zero up to b.
// Instead of F, this takes
//     V(x) = strike - x                                          up to b, and
//     V(x) = F(x) + gain(b) ((x + dividend) / (b + dividend))^-c  above it.
// So V does not jump, and far above b, it is the price of the formula. The value of waiting is the
// discounted mean of V. A mean of a convex function is convex in today's spot.
//
// There are two ways to that mean, and each leaves a mean over one side of b:
// 1. The mean of F is what the formula says today. The rest is the mean of V - F, which is gain(x)
//    up to b.
// 2. The plan to exercise right after the ex-date in any case has a closed form. The rest is the
//    mean of V - (strike - x). That is zero up to b, and above it, it contains -gain(x).
// The second way is better if someone will almost surely exercise. In between, the pricer takes a
// little of both.
//
// On each side, a polynomial goes through gain(b) and the gain at three more points. Its variable
// is how far ln(x + dividend) is from b. Below b, the gain comes from errors of the boundary later
// on, so it falls like a bell curve. There, the polynomial is a factor of such a curve. The means
// of all these have closed forms. Neither the points nor the polynomials depend on today's spot. So
// each way is the mean of one function of the stock, and its derivatives in the spot are exact.
namespace dp::fast {

// The first ex-date, in units of the spot, and the boundary right after it.
template <bool greeks>
struct FirstExDate {
    using Scalar = Number<greeks, float>;
    double time;
    double next;  // from there to the next ex-date, or to expiry
    double strike;
    double dividend;
    Scalar boundary;  // in units of the strike
    Scalar level;     // ln(boundary + dividend)
};

// Above b, the correction falls by a factor of e for so many standard deviations. They are those of
// the stock from the first ex-date to the next one. This is 1 / c in the formula above.
inline constexpr float waiting_width = 0.4F;
// The correction ends if today's spot is far above b. These are standard deviations of the stock
// from today to the next ex-date after the first one.
inline constexpr float waiting_fades = 0.6F;
inline constexpr float waiting_ends = 1.2F;

// The bell curve below b is exp(-a u^2 / 2) for a distance of u standard deviations of the stock
// right before the ex-date. Here, a is this number times the time to the first ex-date, divided by
// the time to the next one.
inline constexpr float waiting_bell = 1.5F;

// Below, z is how many standard deviations b + dividend is above the middle of the log of the
// stock right before the ex-date. Everything that changes with z does so smoothly: from the first
// of two numbers, over a range that is as wide as the second one.
struct Change {
    float from;
    float width;
};
inline constexpr Change first_point{-3.0F, 0.75F};   // comes in for the first way
inline constexpr Change other_points{-2.0F, 0.75F};  // come in for the first way
inline constexpr Change second_way{2.0F, 0.75F};     // takes over
inline constexpr Change only_the_plan{4.0F, 0.5F};   // is left of the second way

// Nobody exercises a put above the strike. If b is higher than so many strikes, the put is far
// outside the range of the network. Then nothing is corrected, because no way to V makes sense.
inline constexpr float highest_boundary = 1.25F;

// One before the change, and zero behind it.
template <class T>
[[nodiscard]] inline T before(const Change& change, const T& z) {
    return smooth_fall(T((z - change.from) * (1.0F / change.width)));
}

// --- The mean of a polynomial --------------------------------------------------------------------

// For each place of a vector, a polynomial of the third degree.
struct Polynomials {
    Wide constant{};
    Wide first{};
    Wide second{};
    Wide third{};
};

// The means of these polynomials of u over all u > 0, for a normal number u with a mean of z.
template <class T>
[[nodiscard]] inline T means_of(const Polynomials& factors, const T& z) {
    // The means of 1, u, u^2, and u^3. Each has a derivative of k times the mean before it.
    const Normal<Wide> at = quick_normal(jet::value(z));
    const Wide one = jet::value(z) * at.cdf + at.pdf;
    const Wide two = jet::value(z) * one + at.cdf;
    const Wide three = jet::value(z) * two + 2.0F * one;
    return jet::chain(z,
                      Wide(factors.constant * at.cdf + factors.first * one + factors.second * two +
                           factors.third * three),
                      Wide(factors.constant * at.pdf + factors.first * at.cdf +
                           2.0F * factors.second * one + 3.0F * factors.third * two),
                      Wide(at.pdf * (factors.first - factors.constant * jet::value(z)) +
                           2.0F * factors.second * at.cdf + 6.0F * factors.third * one));
}

// The points. The first four places of a vector hold b and the points below it, and the next four
// hold b and the points above it.
struct WaitingPoints {
    static constexpr std::size_t each = 4;
    static constexpr std::size_t used = 2U * each;
    // Their distances from b, in standard deviations of the stock right before the ex-date. Below
    // b, the bell curve makes them smaller, see correct_waiting.
    static constexpr std::array<double, used> distance{0.0, 0.7, 2.0, 3.7, 0.0, 0.2, 0.6, 1.3};

    // Each polynomial is one at its own point and zero at `others` of the same side.
    [[nodiscard]] static Polynomials through(const std::size_t side, const std::size_t count) {
        Polynomials result;
        for (std::size_t own = side; own < side + count; ++own) {
            std::array<double, each> factors{1.0};
            for (std::size_t other = side; other < side + count; ++other) {
                if (other != own) {
                    const double scale = 1.0 / (distance[own] - distance[other]);
                    for (std::size_t k = each - 1U; k > 0; --k) {
                        factors[k] = scale * (factors[k - 1U] - distance[other] * factors[k]);
                    }
                    factors[0] *= -scale * distance[other];
                }
            }
            result.constant[own] = static_cast<float>(factors[0]);
            result.first[own] = static_cast<float>(factors[1]);
            result.second[own] = static_cast<float>(factors[2]);
            result.third[own] = static_cast<float>(factors[3]);
        }
        return result;
    }

    Wide below{0.0F, -0.7F, -2.0F, -3.7F};
    Wide above{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.2F, 0.6F, 1.3F};
    // Below b: through all points, or through b and the first one, or only the gain at b.
    Polynomials all_below = through(0, each);
    Polynomials line_below = through(0, 2);
    Polynomials only_b = through(0, 1);
    Polynomials all_above = through(each, each);
};
inline const WaitingPoints waiting_points;

// The mean of exp(-steepness * (Z - z)) over the normal numbers Z above z. The steepness only
// changes from day to day.
template <bool greeks>
[[nodiscard]] inline DatedSpotNumber<greeks, float> mean_of_fall(
    const DatedSpotNumber<greeks, float>& z, const DatedNumber<greeks, float>& steepness) {
    const float v = jet::value(z);
    const float steep = jet::value(steepness);
    const float x = v + steep;
    const Normal<Wide> at = quick_normal(Wide{v, -x});
    float mean = 0.0F;
    if (x > 0.0F) {
        // The chance to be above x, divided by the density there. The relative error of this
        // polynomial is below 3e-5.
        const float t = 1.0F / (1.0F + 0.33F * x);
        const float square = t * t;
        const float chance = t * ((0.329992793F + t * 0.329949001F) +
                                  square * ((0.29913388F + t * 0.177701393F) +
                                            square * (0.268906008F - t * 0.15239668F)));
        mean = at.pdf[0] * chance;
    } else {
        mean = falling_exponential(Wide{steep * (0.5F * steep + v)})[0] * at.cdf[1];
    }
    const float slope = steep * mean - at.pdf[0];
    auto result = jet::chain(z, mean, slope, steep * slope + v * at.pdf[0]);
    if constexpr (greeks) {
        result.others[date_input] += (x * mean - at.pdf[0]) * steepness.others[date_input];
    }
    return result;
}

// --- The value of waiting ------------------------------------------------------------------------

// What it is worth to exercise right after the first ex-date in any case.
template <bool greeks>
[[nodiscard]] inline OptionValue<greeks> plan_to_exercise(const FirstExDate<greeks>& date,
                                                          const ExpiryTerms& terms) {
    const Vd discounts = quick_exponential(Vd{-terms.rate * date.time, -terms.borrow * date.time});
    const double paid = (date.strike + date.dividend) * discounts[0];
    OptionValue<greeks> plan{paid - discounts[1], {}, {}};
    if constexpr (greeks) {
        const auto stock = static_cast<float>(discounts[1]);
        plan.parts.spot = {-stock, -stock};
        plan.parts.others[0] = -static_cast<float>(date.time * paid);
    }
    return plan;
}

// How far today's spot is from b, see z above, and which parts of the correction count there.
template <bool greeks>
struct WaitingPlace {
    using Scalar = DatedNumber<greeks, float>;
    using SpotScalar = DatedSpotNumber<greeks, float>;

    WaitingPlace(const FirstExDate<greeks>& date, const DividendDates<greeks>& dates,
                 const float volatility) {
        Scalar sigma{};
        Scalar until_next{};
        value_in(sigma) = volatility;
        value_in(time) = static_cast<float>(date.time);
        value_in(until_next) = static_cast<float>(date.time + date.next);
        if constexpr (greeks) {
            sigma.others[1] = 1.0F;
            time.others[date_input] = -1.0F;
            until_next.others[date_input] = -1.0F;
        }
        root_of_time = square_root(time);
        deviation = sigma * root_of_time;
        auto above = as<SpotScalar>(date.level - dates.growth * time);
        if constexpr (greeks) {
            above.spot[0] = -1.0F;
        }
        z = above * reciprocal(deviation) + 0.5F * deviation;
        part_of_time = root_of_time * reciprocal(square_root(until_next));
        share = smooth_fall(SpotScalar((-1.0F * z * part_of_time - waiting_fades) *
                                       (1.0F / (waiting_ends - waiting_fades))));
        first_way = before(second_way, z);
    }

    Scalar time{};  // until the first ex-date
    Scalar root_of_time;
    Scalar deviation;     // of the log of the stock until then
    Scalar part_of_time;  // the root of its share of the time until the next one
    SpotScalar z;
    SpotScalar share;      // of the whole correction
    SpotScalar first_way;  // how much the first way counts
};

// What V adds to the formula, with both ways. `later.gain(k, x)` says how much more exercise pays
// right after the ex-date at the point k, where the stock costs x. Both are in units of the strike.
template <bool greeks, class Later>
inline void correct_with_points(OptionValue<greeks>& waiting, const OptionValue<greeks>& plan,
                                const WaitingPlace<greeks>& place, const FirstExDate<greeks>& date,
                                const DividendDates<greeks>& dates, const float volatility,
                                Later& later) {
    using Scalar = DatedNumber<greeks, float>;
    using SpotScalar = DatedSpotNumber<greeks, float>;
    using Vector = DatedNumber<greeks, Wide>;
    using SpotVector = DatedSpotNumber<greeks, Wide>;
    const SpotScalar& z = place.z;
    const float now = jet::value(z);

    // The weight of each point, and whether it counts at all. A normal density times the bell curve
    // is another normal density, which is narrower by this factor.
    const WaitingPoints& points = waiting_points;
    const Scalar bell = waiting_bell * place.part_of_time * place.part_of_time;
    const Scalar narrower = reciprocal_root(1.0F + bell);
    SpotVector weights{};
    std::array<bool, WaitingPoints::used> counts{true};
    if (jet::value(place.first_way) > 0.0F) {
        const SpotScalar middle = z * narrower;
        const auto wide_middle = as<SpotVector>(middle);
        if (now < other_points.from + other_points.width) {
            weights = means_of(points.only_b, wide_middle);
            if (now > first_point.from) {
                const SpotVector line = means_of(points.line_below, wide_middle);
                weights = line + before(first_point, z) * (weights - line);
                counts[1] = true;
            }
        }
        if (now > other_points.from) {
            const SpotVector all = means_of(points.all_below, wide_middle);
            weights = all + before(other_points, z) * (weights - all);
            counts[1] = counts[2] = counts[3] = true;
        }
        weights = weights * (narrower * falling_exponential(as<SpotVector>(
                                            SpotScalar(-0.5F * bell * middle * middle))));
    }
    if (jet::value(place.first_way) < 1.0F) {
        weights = weights + means_of(points.all_above, SpotVector(-1.0F * as<SpotVector>(z)));
        counts[5] = counts[6] = counts[7] = true;
    }

    // The stock at each point. The boundary moves with the inputs, too.
    Scalar highest{};  // the boundary before the ex-date
    const auto dividend = static_cast<float>(date.dividend / date.strike);
    value_in(highest) = jet::value(date.boundary) + dividend;
    if constexpr (greeks) {
        jet::each<greek_inputs>(
            [&](const auto i) { highest.others[i] = highest.value * date.level.others[i]; });
    }
    const Vector distance = points.below * narrower;
    const Vector stock = at_least(
        Vector(highest * quick_exponential(Vector(place.deviation * (distance + points.above))) -
               dividend),
        all<Wide>(0.02));

    // What exercise gains there. Below b, this is divided by the bell curve.
    Vector gain{};
    for (std::size_t k = 0; k < WaitingPoints::used; ++k) {
        if (counts[k]) {
            const float x = jet::value(stock)[k];
            const SpotNumber<greeks, float> there = later.gain(k, static_cast<double>(x));
            value_in(gain)[k] = jet::value(there);
            if constexpr (greeks) {
                const float slope = there.spot[0] / x;
                jet::each<greek_inputs>([&](const auto i) { gain.others[i][k] = there.others[i]; });
                jet::each<greek_inputs + 1>(
                    [&](const auto i) { gain.others[i][k] += slope * stock.others[i][k]; });
            }
        }
    }
    const Scalar missing = at_place(gain, 0U);
    gain = with(gain, WaitingPoints::each, missing) *
           quick_exponential(Vector(0.5F * bell * distance * distance));
    const SpotVector means = weights * gain;
    const auto sum_from = [&](const std::size_t side) {
        return total(part_by_part(means, [&](const Wide part) {
            return only((all_places >> 2) == static_cast<std::int32_t>(side / 4U), part);
        }));
    };

    // Both ways, in units of the strike on the ex-date, and then today.
    const Scalar steepness =
        (1.0F / (waiting_width * std::sqrt(static_cast<float>(date.next)))) * place.root_of_time;
    const SpotScalar beyond = missing * mean_of_fall<greeks>(z, steepness);
    Scalar strike{};
    value_in(strike) = static_cast<float>(date.strike) *
                       quick_exponential(Wide{-jet::value(dates.rate * place.time)})[0];
    if constexpr (greeks) {
        strike.others[0] = -place.time.value * strike.value;
        strike.others[date_input] = dates.rate.value * strike.value;
    }
    if (jet::value(place.first_way) > 0.0F) {
        const SpotScalar change = strike * (beyond + sum_from(0));
        add_dated(waiting, SpotScalar(place.share * change), dates, volatility);
    }
    if (jet::value(place.first_way) < 1.0F) {
        OptionValue<greeks> second = plan;
        add_dated(second,
                  SpotScalar(before(only_the_plan, z) * strike *
                             (beyond - sum_from(WaitingPoints::each))),
                  dates, volatility);
        SpotScalar difference{};
        if constexpr (greeks) {
            difference = as<SpotScalar>(waiting.parts - second.parts);
        }
        value_in(difference) = static_cast<float>(waiting.value - second.value);
        if constexpr (greeks) {
            difference.others[date_input] = without_exercise(dates, volatility, difference) +
                                            (waiting.by_date - second.by_date);
        }
        waiting = second;
        add_dated(waiting, SpotScalar(place.first_way * difference), dates, volatility);
    }
}

// Corrects what the formula says that waiting for the first ex-date is worth.
template <bool greeks, class Later>
inline void correct_waiting(OptionValue<greeks>& waiting, const FirstExDate<greeks>& date,
                            const DividendDates<greeks>& dates, const ExpiryTerms& terms,
                            const float volatility, Later& later) {
    if (jet::value(date.boundary) > highest_boundary) {
        return;
    }
    const WaitingPlace<greeks> place(date, dates, volatility);
    const OptionValue<greeks> plan = plan_to_exercise(date, terms);
    if (jet::value(place.z) >= only_the_plan.from + only_the_plan.width) {
        waiting = plan;
        return;
    }
    if (jet::value(place.share) > 0.0F) {
        correct_with_points(waiting, plan, place, date, dates, volatility, later);
    }
    // Everyone can follow the plan. If b is too low, V falls below strike - x next to it. Where the
    // plan takes over, the price has a kink, so delta jumps by a little.
    if (waiting.value < plan.value) {
        waiting = plan;
    }
}

}  // namespace dp::fast
