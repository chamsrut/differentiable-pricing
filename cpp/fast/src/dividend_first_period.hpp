#pragma once

#include <array>
#include <cstddef>

#include "dividend_formula.hpp"

// Exercise before the first ex-date, or before expiry if there is no dividend, with all Greeks.
//
// What this exercise is worth follows the equation of Black and Scholes, so gamma can come from the
// other Greeks. Next to today's boundary, that is the only accurate way. It needs the derivative in
// today's date. No dividend is paid before these times, so everything is written out here.
namespace dp::fast {

// Sums over the points.
struct FirstPeriodSums {
    Wide value{};
    Wide spot{};
    Wide rate{};
    Wide volatility{};
    Wide date{};   // for a boundary that stays where it is
    Wide moved{};  // because the boundary moves from day to day

    [[nodiscard]] DatedSpotNumber<true, Wide> finished(const Option<true>& option) const {
        const Wide per = option.volatility.per;
        DatedSpotNumber<true, Wide> x;
        x.value = value;
        x.spot[0] = spot;
        x.spot[1] =
            2.0F * per * per * (option.rate.value * value - option.growth.value * spot - date) +
            spot;
        x.others = {rate, volatility, moved};
        return x;
    }
};

// How the log of the boundary changes at a point. With the date, the point moves along a boundary
// that stays where it is. `moved` is how the boundary itself moves, per year.
struct BoundaryChanges {
    Wide rate;
    Wide volatility;
    Wide date;
    Wide moved;
};

// Adds what exercise earns at the time u, times `weight`. With the rate and with the date, both
// change by the shares `by_rate` and `by_date` of themselves.
template <bool Cost>
[[gnu::always_inline]] inline void add_earned(FirstPeriodSums& sums, const Option<true>& option,
                                              const Wide u, const Wide log_boundary,
                                              const BoundaryChanges& change, const Wide weight,
                                              const Wide by_rate, const Wide by_date) {
    const float rate = option.rate.value;
    const float growth = option.growth.value;
    const Wide per_root = reciprocal_root(u);
    const Wide root_of_u = u * per_root;
    const Wide deviation = option.volatility.value * root_of_u;
    const Wide per_deviation = per_root * option.volatility.per;
    const Wide away = (log_boundary - growth * u) * per_deviation;
    const Wide back = 0.5F * deviation - away;  // how the root changes with ln(deviation)
    const Normal<Wide> at = quick_normal(Wide(away + 0.5F * deviation));
    const Wide discount = weight * quick_exponential(-(rate * u));
    const Wide money = discount * option.strike;
    const Wide paid = money * at.cdf;
    Wide worth = rate * paid;
    Wide density = rate * money * at.pdf;
    Wide kept{};
    Wide lost{};
    if constexpr (Cost) {
        const Wide costs = discount * option.borrow;
        lost = costs * quick_exponential(log_boundary) * at.pdf;
        kept = costs * quick_exponential(growth * u) * cumulative(Wide(away - 0.5F * deviation));
        worth -= kept;
        density -= lost;
    }
    const Wide per_log = density * per_deviation;
    const Wide by_time = worth + (0.5F * (density * back + lost * deviation) -
                                  u * (growth * (per_log + kept) + rate * worth));
    sums.value += worth;
    sums.spot -= per_log + kept;
    sums.rate += per_log * (change.rate - u) + paid - u * (worth + kept) + by_rate * by_time;
    sums.volatility +=
        per_log * change.volatility + density * back * option.volatility.per + lost * root_of_u;
    sums.date += per_log * change.date + by_date * by_time;
    sums.moved += per_log * change.moved;
}

// How the first period changes from day to day, per year: the terms of its correction, and its
// width relative to itself.
struct FirstPeriodChanges {
    std::array<Wide, correction_terms> terms;
    Wide width;
};

// The points move with the inputs, in proportion to the time from today to the last moment at which
// exercise can pay. Otherwise the derivatives would depend on what happens right after today, which
// these points do not see.
template <bool Cost, class Time>
class FirstPeriod {
   public:
    using Vector = Number<true, Wide>;

    [[gnu::always_inline]] FirstPeriod(const Option<true>& option,
                                       const PeriodBoundary<true>& boundary,
                                       const FirstPeriodChanges& changes,
                                       const LatePolynomial<Vector>& late,
                                       const PeriodTimes<Time>& times, const Placement& placement)
        : option_(option),
          boundary_(boundary),
          changes_(changes),
          late_(late),
          times_(times),
          placement_(placement),
          per_length_(reciprocal(maximum(times.to - boundary.wait.value, all<Wide>(1e-9)))),
          length_by_rate_(-boundary.wait.others[0] * per_length_),
          per_width_(reciprocal(boundary.beginning.width.value)),
          per_tilt_(Cost ? reciprocal(boundary.tilt.value + empty) : Wide{}),
          per_one_today_(Cost ? reciprocal(1.0F - boundary.tilt.value * boundary.beginning.b.value)
                              : Wide{}),
          curvature_today_(shape::at(boundary.beginning.p.value).curvature) {
        const Wide per_longer = reciprocal(boundary.longer.value);
        const Wide per_deviation = reciprocal(boundary.deviation.value);
        for (std::size_t i = 0; i < 2U; ++i) {
            longer_by_[i] = boundary.longer.others[i] * per_longer;
            width_by_[i] = boundary.beginning.width.others[i] * per_width_;
            deviation_by_[i] = boundary.deviation.others[i] * per_deviation;
        }
    }

    // Adds one point, for places that belong to different options. Or sixteen points of one option.
    template <class Node>
    [[gnu::always_inline]] void add(FirstPeriodSums& sums, const Node& node,
                                    const Node& weight) const {
        const auto& p = boundary_;
        const Wide volatility = option_.volatility.value;
        const Wide unit = p.unit.value;
        const Wide deviation = p.deviation.value;
        const Wide longer = p.longer.value;
        const Wide tilt = p.tilt.value;
        const Wide ratio = deviation * per_tilt_;

        const auto [place, density] = point_at<Cost>(placement_, node, weight);
        const auto [b, slope, curvature] = shape::at(place);
        const Wide per_place = 1.0F - shape::share_of_b * slope;
        const Wide w = place - shape::share_of_b * b;
        const Wide rise = quick_exponential(w) * shape::zeta_scale;
        const Wide rise_by_place = rise * per_place;
        const Wide whole = rise + (1.0F - shape::zeta_scale);
        Wide left = longer * whole;  // the time from the point to the ex-date
        Wide speed = longer * rise_by_place;
        Wide per_one = all<Wide>(1.0);
        if constexpr (Cost) {
            per_one = reciprocal(1.0F - tilt * b);
            left *= per_one;
            speed = longer * per_one * (rise_by_place + whole * tilt * slope * per_one);
        }
        const Wide u = time_at < Cost ? 1 : 0 > (node, b, slope, curvature, rise, whole * per_one);

        // How the time to the ex-date changes at this point, and how far the place moves for it.
        const Wide left_by_rate = -(u * length_by_rate_);
        const Wide left_by_date = u * per_length_ - 1.0F;
        const Wide per_speed = reciprocal(maximum(speed, all<Wide>(1e-12)));
        Wide fixed_by_rate = longer_by_[0];
        Wide moves_by_volatility{};
        if constexpr (Cost) {
            fixed_by_rate += b * per_one * p.tilt.others[0];
            moves_by_volatility =
                -(left * (longer_by_[1] + b * per_one * p.tilt.others[1])) * per_speed;
        }
        const Wide moves_by_rate = (left_by_rate - left * fixed_by_rate) * per_speed;
        const Wide moves_by_date = left_by_date * per_speed;

        // The boundary there.
        const Wide z = per_width_ * (w + shape::least_width);
        const Wide square = z * z;
        const auto polynomial = [&](const auto& term) {
            return Wide((term(0) + z * term(1)) +
                        square * ((term(2) + z * term(3)) + square * term(4)));
        };
        const Wide correction = polynomial([&](const std::size_t k) { return p.terms[k].value; });
        const Wide steepness = (p.terms[1].value + 2.0F * z * p.terms[2].value) +
                               square * (3.0F * p.terms[3].value + 4.0F * z * p.terms[4].value);
        const Wide time = times_.rest + left;
        const Wide per_time_root = reciprocal_root(time);
        const Wide time_root = time * per_time_root;
        const Wide fourth = time_root * reciprocal_root(time_root);
        const Wide x = fourth * late_.per_length + late_.shift;
        const Wide x_square = x * x;
        const auto late_polynomial = [&](const auto& term) {
            return Wide((term(0) + x * term(1)) +
                        x_square * ((term(2) + x * term(3)) + x_square * (term(4) + x * term(5))));
        };
        const auto late_term = [&](const std::size_t k) { return late_.term[k].value; };
        const Wide late = late_polynomial(late_term) - p.late_rest.value;
        const Wide late_slope = (0.25F * late_.per_length) * fourth *
                                (per_time_root * per_time_root) *
                                ((late_term(1) + 2.0F * x * late_term(2)) +
                                 x_square * ((3.0F * late_term(3) + 4.0F * x * late_term(4)) +
                                             5.0F * x_square * late_term(5)));
        Wide log_boundary =
            ((p.base.value + deviation * b) + unit * correction) - volatility * late;
        Wide by_place = deviation * slope + unit * steepness * per_width_ * per_place;
        std::array<Wide, 2> cost_by{};
        if constexpr (Cost) {
            // ln(1 + t) - t
            const Wide zeta = rise - shape::zeta_scale;
            const Wide below = tilt * b + zeta;
            const Wide per_zeta = reciprocal(zeta + 1.0F);
            const Wide y = minimum(below, Wide{}) * per_zeta;
            const Wide t = maximum(ratio * y, all<Wide>(-0.9999));
            log_boundary += quick_logarithm(t + 1.0F) - t;
            const Wide outer = only((below < 0.0F) & (t > -0.9999F), -t * reciprocal(t + 1.0F));
            by_place += outer * ratio * per_zeta * (tilt * slope + rise_by_place * (1.0F - y));
            for (std::size_t i = 0; i < 2U; ++i) {
                const Wide tilt_by = p.tilt.others[i] * per_tilt_;
                cost_by[i] =
                    outer * (t * (deviation_by_[i] - tilt_by) + deviation * b * tilt_by * per_zeta);
            }
        }
        const Wide by_width = -(unit * steepness * z);
        const Wide by_time = volatility * late_slope;
        const auto change_with = [&](const std::size_t i, const Wide moves, const Wide left_by) {
            const Wide own = polynomial([&](const std::size_t k) { return p.terms[k].others[i]; });
            const Wide late_by =
                late_polynomial([&](const std::size_t k) { return late_.term[k].others[i]; }) -
                p.late_rest.others[i];
            return Wide(((p.base.others[i] + p.deviation.others[i] * b) +
                         (p.unit.others[i] * correction + unit * own)) +
                        (by_width * width_by_[i] - volatility * late_by) +
                        (moves * by_place - by_time * left_by) + cost_by[i]);
        };
        const Wide terms_moved = polynomial([&](const std::size_t k) { return changes_.terms[k]; });
        const BoundaryChanges change{change_with(0, moves_by_rate, left_by_rate),
                                     change_with(1, moves_by_volatility, Wide{}) - late,
                                     moves_by_date * by_place - by_time * left_by_date,
                                     unit * terms_moved + by_width * changes_.width};
        add_earned<Cost>(sums, option_, u, log_boundary, change, speed * density, length_by_rate_,
                         -per_length_);
    }

   private:
    // The time from today to a point. Shortly after today it is the small difference of two times.
    // Their rounding would disturb delta next to today's boundary, so this takes the differences
    // from how far the point lies below the place that belongs to today.
    template <int cost, class Node>
    [[nodiscard, gnu::always_inline]] Wide time_at(const Node& node, const Wide b, const Wide slope,
                                                   const Wide curvature, const Wide rise,
                                                   const Wide stretched) const {
        const auto& today = boundary_.beginning;
        const Wide below =
            below_top<(cost > 0)>(placement_, node) + (today.p.value - placement_.top);
        // The curve is a polynomial of fourth order. For those, this difference is exact.
        const Wide b_close = below * (0.5F * (today.slope.value + slope) -
                                      (1.0F / 12.0F) * below * (curvature_today_ - curvature));
        const Wide b_below = below < 0.03F ? b_close : today.b.value - b;
        const Wide w_below = below - shape::share_of_b * b_below;
        Wide fallen = w_below < 0.1F ? today.rise.value * decay(w_below) : today.rise.value - rise;
        if constexpr (cost > 0) {
            fallen = per_one_today_ * (fallen + stretched * boundary_.tilt.value * b_below);
        }
        return maximum(boundary_.longer.value * fallen, all<Wide>(1e-10));
    }

    const Option<true>& option_;
    const PeriodBoundary<true>& boundary_;
    const FirstPeriodChanges& changes_;
    const LatePolynomial<Vector>& late_;
    const PeriodTimes<Time>& times_;
    const Placement& placement_;
    Wide per_length_;
    Wide length_by_rate_;
    Wide per_width_;
    Wide per_tilt_;
    Wide per_one_today_;
    Wide curvature_today_;
    // Relative changes.
    std::array<Wide, 2> longer_by_;
    std::array<Wide, 2> width_by_;
    std::array<Wide, 2> deviation_by_;
};

}  // namespace dp::fast
