#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dividend_curves.hpp"
#include "dividend_dates.hpp"
#include "late_boundary.hpp"
#include "numbers.hpp"

// What early exercise of a put on a stock with cash dividends is worth, from its exercise boundary.
//
// The value is an integral over the time to expiry, with one part for each period between two
// dividends. At a time u from now it earns the interest on the strike, less the borrow cost of the
// stock, whenever the stock is below the boundary. All amounts are in units of the spot.
//
// Every function here works on sixteen places side by side. They hold the points of one integral,
// or one point for sixteen options.
namespace dp::fast {

template <bool greeks>
struct Option {
    using Scalar = RateNumber<greeks, float>;

    // Without any derivatives.
    [[nodiscard]] Option<false> plain() const {
        return {jet::value(rate), jet::value(growth),
                borrow,           strike,
                log_strike,       Volatility<false>(volatility.value, volatility.per)};
    }

    Scalar rate;
    Scalar growth;  // the rate less the borrow cost
    float borrow;
    Wide strike;
    Wide log_strike;
    Volatility<greeks> volatility;
};

// The dividends that are paid before a point, see dividend_dates.hpp. `Amount` is a vector if the
// places belong to different times.
template <bool greeks, class Amount, std::size_t Groups>
struct Earlier : EarlierDividends<Amount, Groups> {
    std::array<Number<greeks, Wide>, Groups> drift;  // the variance times the date

    Earlier() = default;
    Earlier(const EarlierDividends<Amount, Groups>& dividends, const Volatility<greeks>& volatility)
        : EarlierDividends<Amount, Groups>(dividends) {
        for (std::size_t g = 0; g < Groups; ++g) {
            drift[g] = volatility.times(volatility.times(this->date[g]));
        }
    }
    [[nodiscard]] auto plain() const {
        const auto values = [](const auto& x) {
            std::array<std::remove_cvref_t<decltype(jet::value(x[0]))>, Groups> y;
            for (std::size_t g = 0; g < Groups; ++g) {
                y[g] = jet::value(x[g]);
            }
            return y;
        };
        Earlier<false, typename jet::TraitsOf<Amount>::Value, Groups> result{};
        if constexpr (Groups > 0U) {
            result.value = values(this->value);
            result.date = values(this->date);
            result.overlap = values(this->overlap);
            result.drift = values(drift);
            result.dates = jet::value(this->dates);
            result.pairs = jet::value(this->pairs);
        }
        return result;
    }
};

// The spot, which is one.
template <bool greeks>
[[nodiscard]] inline SpotNumber<greeks, float> unit_spot() {
    if constexpr (greeks) {
        return {1.0F, {1.0F, 1.0F}, {}};
    } else {
        return 1.0F;
    }
}

// --- The stock after several dividends -----------------------------------------------------------

// The stock and the dividends move almost together, with one normal number y. The stock is below a
// level when y is below `root`, where the sum of exp(a - k^2 / 2 - k y) over the stock and the
// dividends is one, in units of the level.
template <bool greeks, std::size_t Groups>
struct StockLaw {
    using Vector = Number<greeks, Wide>;
    SpotNumber<greeks, Wide> root;
    Vector k_of_stock;
    Vector per_k;  // its reciprocal
    std::array<Vector, Groups> k;
};

// At the time u, for a level with this logarithm. `drift` is the growth until then.
template <bool greeks, class Amount, std::size_t Groups, class Time, class Drift, class Level>
[[nodiscard, gnu::always_inline]] inline StockLaw<greeks, Groups> stock_law(
    const Option<greeks>& option, const Earlier<greeks, Amount, Groups>& earlier, const Time& u,
    const Drift& drift, const Level& log_level) {
    using Vector = Number<greeks, Wide>;
    const Volatility<greeks>& volatility = option.volatility;
    StockLaw<greeks, Groups> law;
    if constexpr (Groups == 0U) {
        const Time per_root = reciprocal_root(u);
        law.per_k = volatility.over(per_root);
        law.k_of_stock = volatility.times(u * per_root);
        SpotNumber<greeks, float> log_spot{};
        if constexpr (greeks) {
            log_spot.spot[0] = 1.0F;
        }
        law.root = ((log_level - drift) - log_spot) * law.per_k + 0.5F * law.k_of_stock;
        return law;
    } else {
        const Vector beta = quick_exponential(Vector(drift - log_level));
        const Vector own = u + beta * earlier.dates;
        const Vector per_root = volatility.times(
            reciprocal_root(Vector(own + beta * (earlier.dates + beta * earlier.pairs))));
        const Vector k0 = own * per_root;
        const Vector a0 =
            ((log_level - drift) + volatility.times(volatility.times(u))) - 0.5F * k0 * k0;
        law.k_of_stock = k0;
        law.per_k = reciprocal(k0);
        auto& k = law.k;
        // What each group adds to the sum at y.
        const auto share_at = [&](const std::size_t g, const Wide y) {
            const Wide kg = jet::value(k[g]);
            const Wide exponent = jet::value(earlier.drift[g]) - kg * (0.5F * kg + y);
            return jet::value(earlier.value[g]) *
                   safe_exponential(minimum(exponent, all<Wide>(20.0)));
        };
        // From the root for the stock alone, a step of Halley's method for the log of the sum.
        Wide y = jet::value(a0) * jet::value(law.per_k);
        std::array<Wide, Groups> share;
        Wide s0{};
        Wide s1{};
        Wide s2{};
        for (std::size_t g = 0; g < Groups; ++g) {
            k[g] = (earlier.date[g] + beta * earlier.overlap[g]) * per_root;
            const Wide kg = jet::value(k[g]);
            share[g] = share_at(g, y);
            const Wide weighted = kg * share[g];
            s0 += share[g];
            s1 += weighted;
            s2 += kg * weighted;
        }
        const Wide all_shares = s0 + 1.0F;
        const Wide per_share = reciprocal(all_shares);
        const Wide own_k = jet::value(k0);
        const Wide k_mean = (own_k + s1) * per_share;
        const Wide k_square = (own_k * own_k + s2) * per_share;
        const Wide excess = quick_logarithm(all_shares);
        const Wide square = k_mean * k_mean;
        y += excess * k_mean *
             reciprocal(maximum(square - 0.5F * excess * (k_square - square), 0.5F * square));
        if constexpr (greeks) {
            // How the root moves with everything in its equation. The share of the stock is the
            // rest to one. Only far away, where the root may not be accurate, it could become too
            // small.
            Wide rest = all<Wide>(1.0);
            for (std::size_t g = 0; g < Groups; ++g) {
                share[g] = share_at(g, y);
                rest -= share[g];
            }
            rest = maximum(rest, all<Wide>(0.01));
            Wide mean = rest * k0.value;
            Wide squares = mean * k0.value;
            std::array<Wide, greek_inputs> change;
            jet::each<greek_inputs>(
                [&](const auto i) { change[i] = rest * (a0.others[i] - y * k0.others[i]); });
            for (std::size_t g = 0; g < Groups; ++g) {
                const Wide weighted = share[g] * k[g].value;
                mean += weighted;
                squares += weighted * k[g].value;
                const Wide both = k[g].value + y;
                jet::each<greek_inputs>([&](const auto i) {
                    change[i] += share[g] * (earlier.drift[g].others[i] - both * k[g].others[i]);
                });
                change[0] += share[g] * (earlier.value[g].others[0] *
                                         reciprocal(earlier.value[g].value + empty));
            }
            const Wide per = reciprocal(mean);
            law.root.value = y;
            law.root.spot[0] = -per;
            law.root.spot[1] = (squares - mean * mean) * (per * per * per);
            jet::each<greek_inputs>([&](const auto i) { law.root.others[i] = change[i] * per; });
        } else {
            law.root = y;
        }
        return law;
    }
}

// The mean of the stock where it is below the level, in units of exp(drift). `chance` is that of
// the stock being below. Each dividend has a chance of its own, between that of the stock and
// `chance`. A cubic with the right values and slopes at both ends gives them.
template <bool greeks, class Amount, std::size_t Groups>
[[nodiscard, gnu::always_inline]] inline SpotNumber<greeks, Wide> stock_below(
    const Earlier<greeks, Amount, Groups>& earlier, const StockLaw<greeks, Groups>& law,
    const SpotNumber<greeks, Wide>& chance) {
    using SpotVector = SpotNumber<greeks, Wide>;
    const SpotVector lower_root = law.root - law.k_of_stock;
    const SpotVector chance_of_stock = cumulative(lower_root);
    SpotVector stock = unit_spot<greeks>() * chance_of_stock;
    if constexpr (Groups > 0U) {
        const SpotVector slope_low = law.k_of_stock * density(lower_root);
        const SpotVector slope_high = law.k_of_stock * density(law.root);
        const SpotVector rise = chance - chance_of_stock;
        const SpotVector two = 3.0F * rise - 2.0F * slope_low - slope_high;
        const SpotVector three = slope_low + slope_high - 2.0F * rise;
        for (std::size_t g = 0; g < Groups; ++g) {
            const auto x = law.k[g] * law.per_k;
            stock = stock -
                    earlier.value[g] * (chance_of_stock + x * (slope_low + x * (two + x * three)));
        }
    }
    return stock;
}

// What early exercise earns at the time u, times `weight`.
template <bool Cost, bool greeks, class Amount, std::size_t Groups, class Time, class Level,
          class Weight>
[[nodiscard, gnu::always_inline]] inline SpotNumber<greeks, Wide> earned(
    const Option<greeks>& option, const Earlier<greeks, Amount, Groups>& earlier, const Time& u,
    const Level& log_boundary, const Weight& weight) {
    const auto drift = option.growth * u;
    const auto discount = weight * quick_exponential(-(option.rate * u));
    const StockLaw<greeks, Groups> law = stock_law(option, earlier, u, drift, log_boundary);
    const SpotNumber<greeks, Wide> chance = cumulative(law.root);
    const auto interest = option.rate * option.strike;
    if constexpr (Cost) {
        const auto cost = option.borrow * quick_exponential(drift);
        return discount * (interest * chance - cost * stock_below(earlier, law, chance));
    } else {
        return discount * interest * chance;
    }
}

// 1 - exp(-x) for a small x.
template <class T>
[[nodiscard]] inline T decay(const T& x) {
    return x * (1.0F - x * (0.5F - x * (0.16666667F - x * (0.041666667F - x * 0.0083333333F))));
}

// --- Where the points of a period lie ------------------------------------------------------------

// Points between 0, which is the beginning of a period, and 1. Thirty-two of them fill two vectors.
// Eight fill a vector twice, for two periods.
struct PointRule {
    std::size_t vectors;
    alignas(64) std::array<float, 4U * wide> node{};
    alignas(64) std::array<float, 4U * wide> weight{};

    explicit PointRule(const std::size_t points) : vectors(points > wide ? points / wide : 1U) {}
    void set(const std::size_t point, const double at, const double with_weight) {
        node[point] = static_cast<float>(at);
        weight[point] = static_cast<float>(with_weight);
    }
};
[[nodiscard]] inline PointRule gauss_points(const std::size_t points) {
    PointRule rule(points);
    const GaussLegendre own = gauss_legendre(static_cast<int>(points));
    for (std::size_t k = 0; k < rule.vectors * wide; ++k) {
        rule.set(k, 0.5 * (1.0 + own.nodes[k % points]), 0.5 * own.weights[k % points]);
    }
    return rule;
}
// Evenly spaced points, for an integrand that falls to zero before the end. The largest gap between
// two of them is a third smaller than between the points of Gauss. The first six lie elsewhere.
// They correct the beginning, where the integrand is not zero, for polynomials up to the eleventh
// order. See B. Alpert, Hybrid Gauss-trapezoidal quadrature rules, SIAM J. Sci. Comput. 20 (1999).
[[nodiscard]] inline PointRule even_points(const std::size_t points) {
    constexpr std::array<double, 6> first{0.08964092126, 0.4762968167, 1.151199608,
                                          2.029342202,   3.002547652,  4.000050721};
    constexpr std::array<double, 6> weight{0.2311010786, 0.539779387,  0.7949365368,
                                           0.9421195019, 0.9923242661, 0.9997392295};
    PointRule rule(points);
    const double spacing = 1.0 / (static_cast<double>(points) - 1.0);
    for (std::size_t k = 0; k < points; ++k) {
        const bool corrected = k < first.size();
        rule.set(k, spacing * (corrected ? first[k] : static_cast<double>(k) - 1.0),
                 spacing * (corrected ? weight[k] : 1.0));
    }
    return rule;
}

// The first period gets twice as many points if the strike earns more interest in it than this.
// Without a borrow cost, every period does. That depends neither on the spot nor on the volatility,
// so prices do not jump along a line in one of them.
inline constexpr float much = 0.02F;
// So does the first period, if the spot is fewer standard deviations than this away from today's
// boundary. They are those of the stock until the first ex-date. Along a line in the spot or in the
// volatility, the price jumps there, in tests by at most 6e-7 of the spot.
inline constexpr float close = 1.5F;
// Even closer than this, it gets four times as many.
inline constexpr float closest = 0.06F;
struct PointRules {
    PointRule eight = gauss_points(8);
    PointRule sixteen = gauss_points(16);
    PointRule thirty_two = gauss_points(32);
    PointRule sixty_four = gauss_points(64);
    // With a borrow cost, for later periods.
    PointRule even_sixteen = even_points(16);
    PointRule even_thirty_two = even_points(32);
};
inline const PointRules rules;

// Every place has its own period, or all share one. Then `Time` is a single number.
template <class Time>
struct PeriodTimes {
    Time from;
    Time to;         // the ex-date
    Time rest;       // from there to expiry
    Time amount;     // the dividend, in units of the spot
    Time net_stock;  // log of the spot without the dividends that are paid before the period
};

// The points lie in the place p of dividend_shape.hpp, from `low` to `low + height`.
struct Placement {
    Wide low;
    Wide height;
    Wide steep{};  // with a borrow cost: how much closer the points lie at the low end
    Wide top;      // the place that belongs to the last point
    Wide bend;     // below one, the points lie closer together where the period begins
    Wide speed;    // there: how fast the time to the ex-date changes with the place
    std::uint32_t demanding = 0U;  // periods that need twice as many points
};

// Stock prices that are this many standard deviations away do not matter.
inline constexpr float reach_down = 4.0F;
inline constexpr float reach_up = 4.5F;
// A period is left out if the stock cannot fall to the top of its boundary. That top is where the
// network puts the boundary when the period begins, or this many times PeriodBoundary::unit above
// the start curve, whichever is higher.
inline constexpr float most_lift = 1.0F;
// Otherwise, the points cover the whole curve. Where it is this many units below its top, almost no
// time is left. The points must not end where only the start curve is out of reach, because the
// network can lift the boundary from there. That matters when exercise pays for some more hours,
// because the stock hardly moves until then. Next to the boundary, theta was off by up to a half.
inline constexpr float whole_curve = 3.5F;

// With a borrow cost, the integrand has a long tail towards the low end. The points then lie evenly
// in x, where p - knee = ((1 + m) x - (m - 1) sqrt(x^2 + 1)) / 2 and m is `steep`.
inline constexpr float knee = -2.5F;
// How many standard deviations of the stock sixteen points can cover: 1.4 between two of them.
inline constexpr float covered = 21.0F;
// Exercise is almost certain until the boundary falls if the stock is far below it. The integrand
// then has a steep shoulder where that begins, because the time hardly changes with the place from
// there on. Sixteen points miss up to a ten-thousandth of the interest that the strike earns in the
// period. If the stock is x standard deviations above the boundary at the end of the period, the
// error is smaller by a factor of about exp(-2 x). A period whose interest times that factor is
// more than this part of the spot gets twice as many points. So the price jumps by less than 1e-6
// of the spot there, in tests by at most 6e-7.
inline constexpr float most_interest = 0.008F;
[[nodiscard]] inline Wide to_even(const Wide y, const Wide m) {
    return ((1.0F + m) * y + (m - 1.0F) * square_root(y * y + m)) * reciprocal(2.0F * m);
}

// How fast the time to the ex-date changes with the place.
template <class V, class Part>
[[nodiscard]] inline V speed_at(const V& longer, const V& tilt, const Part& b, const Part& slope,
                                const Part& rise) {
    const V per = reciprocal(V(1.0F - tilt * b));
    return longer * per *
           (rise * (1.0F - shape::share_of_b * slope) +
            (rise + (1.0F - shape::zeta_scale)) * tilt * slope * per);
}

// The time to the ex-date at a place.
template <class V>
[[nodiscard]] inline V time_left_at(const V& longer, const V& tilt, const Wide place) {
    const Wide b = shape::at(place).b;
    const Wide rise = safe_exponential(place - shape::share_of_b * b) * shape::zeta_scale;
    return longer * (rise + (1.0F - shape::zeta_scale)) * reciprocal(V(1.0F - tilt * b));
}

template <bool Cost, bool greeks, class Time>
[[nodiscard, gnu::always_inline]] inline Placement placement(const Option<greeks>& option,
                                                             const PeriodBoundary<greeks>& period,
                                                             const PeriodTimes<Time>& times) {
    const Wide volatility = option.volatility.value;
    const float growth = jet::value(option.growth);
    const Wide base = jet::value(period.base);
    const Wide end = jet::value(period.beginning.p);
    const Wide unit = jet::value(period.unit);
    const Wide deviation = jet::value(period.deviation);
    // The latest time at which someone may exercise.
    const Wide latest = maximum(times.to - jet::value(period.wait), all<Wide>(1e-9));
    const Wide spread = volatility * square_root(latest);
    const Wide moved = growth * latest;
    // How low the stock can get, relative to ln(after + dividend).
    const Wide low_stock =
        times.net_stock + minimum(growth * times.from + Wide{}, moved) - reach_down * spread - base;
    const Wide top_of_boundary =
        maximum(deviation * jet::value(period.beginning.b) + most_lift * unit, Wide(period.risen));
    const WideBits reached = low_stock < top_of_boundary;
    Placement at;
    at.top = end;
    if constexpr (Cost) {
        const Wide per_deviation = reciprocal(deviation);
        // The place at which the boundary is this far from ln(after + dividend).
        const auto place_of = [&](const Wide log_level) {
            return shape::where(minimum(log_level * per_deviation, all<Wide>(-0.0107)));
        };
        const Wide lowest =
            low_stock - whole_curve * unit - 0.5F * volatility * volatility * latest;
        // How far down the curve matters, relative to its level after the ex-date. A put is never
        // worth more than the strike. That lifts the boundary near the ex-date above the start
        // curve, by about the size of the dividend.
        const Wide lifted = 3.0F * times.amount * quick_exponential(-base);
        const Wide down = 1.0F - safe_exponential(minimum(lowest, Wide{})) + lifted;
        // The curve without a borrow cost lies higher, so it comes down to that level further on.
        // From a place of about -2.1 on, it leaves no time.
        const Wide tilt = jet::value(period.tilt);
        const Wide without = maximum(place_of(lowest - lifted), -2.1F - 1e6F * tilt);
        Wide lowest_place = maximum(
            without, shape::where_down(tilt, minimum(down, all<Wide>(1.0)) * per_deviation));
        // If the stock is surely below the boundary when the period begins, the points only cover
        // the time from when that ends. See `surely_earned` for the time before. The end is where
        // the boundary meets the highest stock price of the whole period, which is a little early.
        // That cannot happen in the first period, because the put would be exercised today.
        const auto surely_below = [&](const Wide u) {
            return times.net_stock + growth * u + (reach_up * volatility) * square_root(u) - base;
        };
        const WideBits certain = period.active & (Wide{} + times.from > 0.0F) &
                                 (surely_below(Wide{} + times.from) < period.risen);
        if (bits_of(certain) != 0U) {
            const Wide highest = minimum(surely_below(latest), Wide{});
            at.top = certain ? minimum(place_of(safe_exponential(highest) - 1.0F), end) : end;
            lowest_place = certain ? minimum(lowest_place, at.top - 0.1F) : lowest_place;
        }
        // The chance of exercise falls to zero in the tail. How many points the tail gets depends
        // on how many standard deviations the boundary falls there.
        const Wide at_knee = quick_logarithm(
            maximum(1.0F + (knee / shape::share_of_b) * deviation, all<Wide>(1e-3)));
        const Wide above = (at_knee + base - times.net_stock - moved) * reciprocal(spread);
        const Wide falls = minimum(maximum(above + reach_down, all<Wide>(0.1)), all<Wide>(7.5));
        const Wide upper = maximum(at.top - knee, all<Wide>(1.0));
        const Wide tail = maximum(knee - lowest_place, Wide{});
        const Wide share =
            maximum(upper * falls * reciprocal(covered - falls), minimum(tail, 0.1F * upper));
        at.steep = tail > 0.0F
                       ? minimum(maximum(tail * reciprocal(share), all<Wide>(0.3)), all<Wide>(30.0))
                       : all<Wide>(1.0);
        const Wide below = (base - times.net_stock - moved) * reciprocal(spread);
        const Wide interest = jet::value(option.rate) * option.strike * (times.to - times.from) *
                              falling_exponential(2.0F * minimum(below, Wide{}));
        at.demanding = bits_of((interest > most_interest) & (at.top > knee));
        const Wide high = to_even(at.top - knee, at.steep);
        at.low = minimum(to_even(lowest_place - knee, at.steep), high);
        at.height = high - at.low;
    } else {
        at.low = minimum(all<Wide>(-shape::share_of_b * whole_curve), end);
        at.height = end - at.low;
        at.demanding = bits_of(jet::value(option.rate) * (times.to - times.from) > much);
    }
    at.height = only(period.active & reached, at.height);
    // If the stock is close to the boundary when the period begins, the integrand is steep there.
    const Wide distance =
        (times.net_stock - base - period.risen + growth * times.from) * option.volatility.per;
    const Wide near = times.from + 0.1F * distance * distance;
    const Wide root = square_root(near);
    at.speed =
        speed_at(jet::value(period.longer), jet::value(period.tilt), jet::value(period.beginning.b),
                 jet::value(period.beginning.slope), jet::value(period.beginning.rise));
    // That matters most in the first period. With a borrow cost, the others need their points more
    // where exercise ends.
    Wide strength = all<Wide>(2.0);
    if constexpr (Cost) {
        strength = Wide{} + times.from > 0.0F ? all<Wide>(4.0) : strength;
    }
    const Wide bend =
        strength * root * reciprocal(square_root(near + at.height * at.speed) + root + 1e-12F);
    at.bend = minimum(at.top < end ? all<Wide>(1.0) : bend, all<Wide>(1.0));
    return at;
}

struct Point {
    Wide place;
    Wide density;  // weight times the change of the place
};
template <bool Cost, class Node>
[[nodiscard, gnu::always_inline]] inline Point point_at(const Placement& at, const Node& node,
                                                        const Node& weight) {
    const Wide remaining = (1.0F - at.bend) * node;
    const Wide along = 1.0F - node * (at.bend + remaining);
    const Wide place = at.height * along + at.low;
    const Wide density = (at.bend + 2.0F * remaining) * weight * at.height;
    if constexpr (Cost) {
        const Wide square = place * place + 1.0F;
        const Wide per_root = reciprocal_root(square);
        const Wide more = at.steep + 1.0F;
        const Wide less = at.steep - 1.0F;
        return {knee + 0.5F * (more * place - less * square * per_root),
                density * (0.5F * (more - less * place * per_root))};
    } else {
        return {place, density};
    }
}

// How far the point lies below `top`. This is more accurate than the difference of the two places.
template <bool Cost, class Node>
[[nodiscard, gnu::always_inline]] inline Wide below_top(const Placement& at, const Node& node) {
    const Wide step = at.height * node * (at.bend + (1.0F - at.bend) * node);
    if constexpr (Cost) {
        const Wide high = at.low + at.height;
        const Wide low = high - step;
        const Wide turn = (high + low) * reciprocal(square_root(high * high + 1.0F) +
                                                    square_root(low * low + 1.0F));
        return 0.5F * step * ((1.0F + turn) + at.steep * (1.0F - turn));
    } else {
        return step;
    }
}

// --- Exercise in one period ----------------------------------------------------------------------

// Takes the boundary as the pricer has it. A test can put the exact boundary in its place.
struct OwnBoundary {
    template <class Time, class Level>
    [[nodiscard, gnu::always_inline]] const Level& operator()(const Time&,
                                                              const Level& log_boundary) const {
        return log_boundary;
    }
};

template <bool Cost, bool greeks, class Time, class Amount, std::size_t Groups>
class Period {
   public:
    using Vector = Number<greeks, Wide>;
    using SpotVector = SpotNumber<greeks, Wide>;

    [[gnu::always_inline]] Period(const Option<greeks>& option,
                                  const PeriodBoundary<greeks>& boundary,
                                  const LatePolynomial<Vector>& late,
                                  const PeriodTimes<Time>& times, const Placement& placement,
                                  const Earlier<greeks, Amount, Groups>& earlier)
        : option_(option),
          boundary_(boundary),
          late_(late),
          times_(times),
          placement_(placement),
          earlier_(earlier),
          longer_(time_like(boundary.longer)),
          per_width_(reciprocal(time_like(boundary.beginning.width))) {}

    // What the period adds at one point, for places that belong to different options. Or at sixteen
    // points of one option.
    template <class Node, class Level = OwnBoundary>
    [[nodiscard, gnu::always_inline]] SpotVector at(const Node& node, const Node& weight,
                                                    const Level& level = {}) const {
        const auto [place, density] = point_at<Cost>(placement_, node, weight);
        const auto [b, slope, curvature] = shape::at(place);
        const Wide w = place - shape::share_of_b * b;
        const Wide rise = quick_exponential(w) * shape::zeta_scale;
        Vector log_boundary = boundary_.base + boundary_.deviation * b;
        TimeLike left;  // the time from the point to the ex-date
        TimeLike speed;
        if constexpr (Cost) {
            const Vector& tilt = boundary_.tilt;
            const Wide zeta = rise - shape::zeta_scale;
            left = longer_ * (zeta + 1.0F) * reciprocal(Vector(1.0F - tilt * b));
            speed = speed_at(longer_, tilt, b, slope, rise);
            log_boundary = log_boundary + bounded_by_strike(boundary_.deviation, tilt, b, zeta);
        } else {
            left = longer_ * (rise + (1.0F - shape::zeta_scale));
            speed = longer_ * (rise * (1.0F - shape::share_of_b * slope));
        }
        const TimeLike z = per_width_ * Wide(w + shape::least_width);
        const TimeLike square = z * z;
        const auto& term = boundary_.terms;
        const Vector correction =
            (term[0] + z * term[1]) + square * ((term[2] + z * term[3]) + square * term[4]);
        const Vector late = late_(TimeLike(times_.rest + left)) - boundary_.late_rest;
        log_boundary =
            (log_boundary + boundary_.unit * correction) - option_.volatility.times(late);
        const TimeLike u = at_least(TimeLike(times_.to - left), all<Wide>(1e-10));
        return earned<Cost>(option_, earlier_, u, level(left, log_boundary),
                            TimeLike(speed * density));
    }

    // The points above do not move with the inputs, but the beginning of the period does, because
    // it lies at another place. This is what that adds to the derivatives.
    [[nodiscard, gnu::always_inline]] SpotVector moving_end() const {
        SpotVector result{};
        if constexpr (greeks) {
            const auto& end = boundary_.beginning.p;
            const WideBits counts = (placement_.height > 0.0F) & (placement_.top >= end.value);
            const Wide value =
                earned<Cost>(option_.plain(), earlier_.plain(), Wide(Wide{} + times_.from),
                             Wide(boundary_.base.value + boundary_.risen), placement_.speed);
            jet::each<Cost ? greek_inputs : 1>(
                [&](const auto i) { result.others[i] = only(counts, value * end.others[i]); });
        }
        return result;
    }

   private:
    // Without a borrow cost, no time depends on the volatility.
    using TimeLike = std::conditional_t<Cost, Vector, RateNumber<greeks, Wide>>;
    [[nodiscard]] static TimeLike time_like(const Vector& x) {
        if constexpr (Cost) {
            return x;
        } else {
            return of_rate(x);
        }
    }

    const Option<greeks>& option_;
    const PeriodBoundary<greeks>& boundary_;
    const LatePolynomial<Vector>& late_;
    const PeriodTimes<Time>& times_;
    const Placement& placement_;
    const Earlier<greeks, Amount, Groups>& earlier_;
    TimeLike longer_;
    TimeLike per_width_;
};

// --- Where exercise is certain -------------------------------------------------------------------

// With a borrow cost, the stock can be surely below the boundary when a period begins. Until the
// boundary comes down to the first point, exercise earns the interest on the strike, less the cost
// of the stock. `paid` is the value of the dividends before.
template <bool greeks, class Time, class Amount>
[[nodiscard]] inline SpotNumber<greeks, Wide> surely_earned(const Option<greeks>& option,
                                                            const PeriodBoundary<greeks>& period,
                                                            const PeriodTimes<Time>& times,
                                                            const Placement& placement,
                                                            const Amount& paid) {
    const Wide from = Wide{} + times.from;
    const Number<greeks, Wide> length =
        (times.to - time_left_at(period.longer, period.tilt, placement.top)) - times.from;
    const auto interest = quick_exponential(-(option.rate * from)) *
                          decay(Number<greeks, Wide>(option.rate * length));
    const Number<greeks, Wide> cost = quick_exponential(-(option.borrow * from)) *
                                      decay(Number<greeks, Wide>(option.borrow * length));
    const WideBits certain =
        (placement.height > 0.0F) & (placement.top < jet::value(period.beginning.p));
    return part_by_part(SpotNumber<greeks, Wide>((interest * option.strike + paid * cost) -
                                                 unit_spot<greeks>() * cost),
                        [&](const Wide part) { return only(certain, part); });
}

}  // namespace dp::fast
