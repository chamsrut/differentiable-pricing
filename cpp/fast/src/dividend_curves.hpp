#pragma once

#include <array>
#include <cstddef>

#include "dividend_dates.hpp"
#include "dividend_shape.hpp"
#include "late_boundary.hpp"
#include "numbers.hpp"

// The exercise boundary of a put before each ex-date: a start curve in closed form, and what a
// network or a classical method adds to it.
namespace dp::fast {

// The correction of a period is a polynomial in z, the place within the period. z runs from almost
// 0, where exercise starts to pay, to 1 at the beginning of the period.
inline constexpr std::size_t correction_terms = 5;

// A put is never worth more than its strike. With a borrow cost, that changes the log of the start
// curve near the ex-date by this much. `zeta` is the zeta of dividend_shape.hpp at the place of
// `b`.
template <class V, class Part>
[[nodiscard]] inline V bounded_by_strike(const V& deviation, const V& tilt, const Part& b,
                                         const Part& zeta) {
    const V below = at_most(V(tilt * b + zeta), Wide{});
    const V t = at_least(V(deviation * below * reciprocal(V(tilt * (zeta + 1.0F) + empty))),
                         all<Wide>(-0.9999));
    return quick_logarithm(V(t + 1.0F)) - t;
}

// What the formula has to know about the boundary in a period that ends with an ex-date.
//
// The sixteen places hold sixteen periods of one option, one period of sixteen options, or the
// points of an integral. The boundary is in units of the strike, except where a comment says
// something else. The names in dividend_shape.hpp are delta for `wait`, delta' for `longer`, eps
// for `deviation`, and a for `tilt`.
template <bool greeks>
struct PeriodBoundary {
    using Rated = RateNumber<greeks, Wide>;
    using Vector = Number<greeks, Wide>;

    WideBits active;  // whether exercise can pay in this period
    Rated wait;       // nobody exercises in the last `wait` years before the ex-date
    Vector unit;      // volatility * sqrt(wait), the unit of the corrections
    Vector longer;
    Vector deviation;
    Vector tilt;
    shape::Reach<Vector> beginning;
    Vector late_rest;  // the boundary without dividends at the end of the period
    // What the network or a classical method adds.
    std::array<Vector, correction_terms> terms;
    // ln(after + dividend) in units of the spot, where `after` is the boundary right after the
    // ex-date, and how much the log of the boundary has risen from there at the beginning of the
    // period.
    Vector base;
    Wide risen;

    // The same for the put right after the first ex-date, when the first period is over.
    [[nodiscard]] PeriodBoundary after_first() const {
        const auto next = [](const auto& x) {
            return part_by_part(x,
                                [](const Wide part) { return take(part, (all_places + 1) & 15); });
        };
        PeriodBoundary later;
        later.active = take(active, (all_places + 1) & 15);
        later.wait = next(wait);
        later.unit = next(unit);
        later.longer = next(longer);
        later.deviation = next(deviation);
        later.tilt = next(tilt);
        later.beginning = {next(beginning.p), next(beginning.b), next(beginning.slope),
                           next(beginning.width), next(beginning.rise)};
        later.late_rest = next(late_rest);
        later.base = next(base);
        later.risen = next(risen);
        return later;
    }
};

// How the numbers at the beginning of a period change per year if it begins later, as the first one
// does from day to day. See PeriodCurve for their names. The start curve itself stays where it is.
struct LaterBeginning {
    Wide share;
    Wide width;
    Wide late_sums;
    Wide rise;
};

// The same with everything that finding the boundary takes.
template <bool greeks>
struct PeriodCurve : PeriodBoundary<greeks> {
    using Rated = RateNumber<greeks, Wide>;
    using Vector = Number<greeks, Wide>;
    using PeriodBoundary<greeks>::active;
    using PeriodBoundary<greeks>::wait;
    using PeriodBoundary<greeks>::unit;
    using PeriodBoundary<greeks>::longer;
    using PeriodBoundary<greeks>::deviation;
    using PeriodBoundary<greeks>::tilt;
    using PeriodBoundary<greeks>::beginning;
    using PeriodBoundary<greeks>::late_rest;

    Wide amount;  // the dividend at the end of the period
    Rated root_of_wait;
    Rated per_root;
    Rated share;       // the length of the period divided by `wait`
    Vector late_sums;  // how much the late boundary changes in the period, in units of sqrt(wait)
    Vector after;      // the boundary right after the ex-date
    Vector rise;       // of the log of the start curve from ln(after + amount) to the beginning

    // When exercise can pay.
    [[gnu::always_inline]] void find_waits(const RateNumber<greeks, float>& per_rate,
                                           const Wide dividend, const Wide length) {
        amount = dividend;
        wait = quick_logarithm(amount + 1.0F) * per_rate;
        active = length > 1.0001F * jet::value(wait);
    }

    // The start curve as if there were no borrow cost.
    [[gnu::always_inline]] void begin(const Volatility<greeks>& volatility, const Wide length) {
        root_of_wait = square_root(wait);
        const Rated per_wait = reciprocal(wait);
        per_root = root_of_wait * per_wait;
        share = at_least(Rated(length * per_wait), all<Wide>(1.0001));
        unit = volatility.times(root_of_wait);
        longer = as<Vector>(wait);
        deviation = unit;
        tilt = Vector{};
        const Wide more = maximum(jet::value(share) - 1.0F, all<Wide>(5e-5));
        const auto start = shape::reach(share, shape::place_of(quick_logarithm(more)));
        beginning = {as<Vector>(start.p), as<Vector>(start.b), as<Vector>(start.slope),
                     as<Vector>(start.width), as<Vector>(start.rise)};
    }

    // What the boundary without dividends adds.
    [[gnu::always_inline]] void add_late(const Vector& at_beginning, const Vector& at_end) {
        late_rest = at_end;
        late_sums = (at_end - at_beginning) * per_root;
        rise = unit * (beginning.b + late_sums);
    }

    // With a borrow cost, exercise at the beginning of a period only pays if the interest on the
    // strike until the ex-date is worth more than the dividend and the cost of the stock. So the
    // boundary there lies below a limit. This is its reciprocal.
    [[nodiscard]] Vector per_highest(const DividendDates<greeks>& dates) const {
        return as<Vector>((dates.borrow * share) * reciprocal(Rated((share - 1.0F) * dates.rate)));
    }
    // Takes `after` below that limit of the next period, without a kink.
    [[gnu::always_inline]] void keep_below(const Vector& per_limit) {
        const Vector x = after * per_limit;
        const Vector square = x * x;
        const Vector fourth = square * square;
        after = after * reciprocal_root(square_root(square_root(Vector(fourth * fourth + 1.0F))));
    }

    // The start curve with a borrow cost. It needs the level `after`. That of the curves without a
    // borrow cost is good enough, if it is kept below its limit.
    [[gnu::flatten, gnu::noinline]] void add_borrow_cost(const DividendDates<greeks>& dates,
                                                         const Volatility<greeks>& volatility) {
        const Vector cost = dates.borrow * after;
        const Vector net =
            at_least(Vector(dates.rate - cost), Wide{} + 0.05F * jet::value(dates.rate));
        const Vector kappa = cost * reciprocal(net);
        const Vector stretch = kappa + 1.0F;
        longer = wait * stretch;
        deviation = volatility.times(square_root(longer));
        tilt = kappa * deviation;
        const Vector shorter = share * reciprocal(stretch);
        const Wide zeta =
            jet::value(shorter) * (1.0F - jet::value(tilt) * jet::value(beginning.b)) - 1.0F;
        Wide place = shape::place_of(quick_logarithm(maximum(zeta, all<Wide>(5e-5))));
        for (int step = 0; step < 3; ++step) {
            place = shape::closer(jet::value(shorter), jet::value(tilt), place);
        }
        beginning = shape::reach(shorter, tilt, place);
        const Vector zeta_there = shorter * (1.0F - tilt * beginning.b) - 1.0F;
        rise = (deviation * beginning.b + unit * late_sums) +
               bounded_by_strike(deviation, tilt, beginning.b, zeta_there);
    }

    // `late_slope` is how fast the boundary without dividends changes at the beginning of the
    // period, per year that is left until expiry.
    [[nodiscard]] LaterBeginning later_beginning(const Wide late_slope) const {
        using Dated = Jet<Wide, 0, 1>;
        const Wide per_longer = reciprocal(jet::value(longer));
        const Wide deviation_ = jet::value(deviation);
        const Wide tilt_ = jet::value(tilt);
        const Wide slope_ = jet::value(beginning.slope);
        const Dated length{jet::value(share) * jet::value(wait) * per_longer, {}, {-per_longer}};
        // The place at the beginning solves the equation of shape::reach.
        const Wide above = 1.0F - tilt_ * jet::value(beginning.b);
        const Wide per_place = 1.0F - shape::share_of_b * slope_;
        const Wide change = jet::value(beginning.rise) * per_place + length.value * tilt_ * slope_;
        const Wide place = -(per_longer * above) * reciprocal(maximum(change, all<Wide>(1e-12)));
        const Dated b{jet::value(beginning.b), {}, {slope_ * place}};
        LaterBeginning result;
        result.share = -jet::value(per_root) * jet::value(per_root);
        result.width = per_place * place;
        result.late_sums = late_slope * jet::value(per_root);
        const Dated zeta = length * (1.0F - tilt_ * b) - 1.0F;
        const Dated bound = bounded_by_strike(Dated{deviation_}, Dated{tilt_}, b, zeta);
        result.rise = (deviation_ * b.others[0] + jet::value(unit) * result.late_sums) +
                      only(tilt_ > 0.0F, bound.others[0]);
        return result;
    }

    // How fast the log of the start curve rises at the beginning of the period, per year.
    [[nodiscard]] Vector slope() const {
        const Vector speed = longer * beginning.rise * (1.0F - shape::share_of_b * beginning.slope);
        return deviation * beginning.slope * reciprocal(at_least(speed, all<Wide>(1e-9)));
    }
};

}  // namespace dp::fast
