#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <type_traits>

#include "dp/fast/math.hpp"
#include "jet.hpp"

// The exercise boundary of a put without dividends.
//
// A put on a stock with cash dividends has this boundary between the last ex-date and expiry.
// Before that, it is the part of the boundary that changes slowly.
namespace dp::fast {

// --- Where the boundary before expiry is needed --------------------------------------------------

// The points of the integral over the time between the last ex-date and expiry, as in step 2. The
// last place is not a point, but the beginning of that time.
struct LastPoints {
    static constexpr std::size_t points = wide - 1U;
    alignas(
        64) std::array<float, wide> root{};  // square root of the share of the time that is left
    alignas(64) std::array<float, wide> log_root{};
    alignas(64) std::array<float, wide> past{};  // the share that is over
    alignas(64) std::array<float, wide> weight{};
    LastPoints() {
        const GaussLegendre rule = gauss_legendre(static_cast<int>(points));
        for (std::size_t q = 0; q < points; ++q) {
            const double angle = std::numbers::pi / 4.0 * (1.0 + rule.nodes[q]);
            const double s = sine(angle);
            const double c = cosine(angle);
            root[q] = static_cast<float>(c);
            log_root[q] = static_cast<float>(logarithm(c));
            past[q] = static_cast<float>(s * s);
            weight[q] = static_cast<float>(rule.weights[q] * std::numbers::pi / 2.0 * s * c);
        }
        root[points] = 1.0F;
    }
};
inline const LastPoints last_points;

// How fast a curve changes at the beginning of that time, from its values at `last_points`. The
// sum of the values with these weights is its derivative in the time that is left, times that time.
// It is that of the cubic through the beginning and three points. More points, or closer ones,
// would let rounding errors grow.
struct SlopeAtBeginning {
    alignas(64) std::array<float, wide> weight{};
    SlopeAtBeginning() {
        constexpr std::array<std::size_t, 3> places{2, 3, 4};
        double sum_{};
        for (const std::size_t j : places) {
            const double at = last_points.past[j];
            double share = 1.0 / at;
            for (const std::size_t m : places) {
                const double other = last_points.past[m];
                share *= m == j ? 1.0 : other / (other - at);
            }
            weight[j] = static_cast<float>(-share);
            sum_ += share;
        }
        weight[LastPoints::points] = static_cast<float>(sum_);
    }
};
inline const SlopeAtBeginning slope_at_beginning;

// The same integral with more points, most of them close to its beginning. If no dividend is left
// and the spot is close to today's boundary, the integrand is steep there. The boundary at these
// points follows from the one at `last_points`, by a polynomial in the angle whose sine and cosine
// they use.
struct CloserPoints {
    static constexpr std::size_t points = 2U * wide;
    static constexpr float reach = 0.5F;  // in standard deviations; further away, 15 are enough
    alignas(64) std::array<float, points> past{};
    alignas(64) std::array<float, points> weight{};
    alignas(64) std::array<std::array<float, points>, wide> from{};  // [place][point]
    CloserPoints() {
        std::array<double, wide> angle{};  // of `last_points`. The last one, today, is zero.
        const GaussLegendre few = gauss_legendre(static_cast<int>(LastPoints::points));
        for (std::size_t j = 0; j < LastPoints::points; ++j) {
            angle[j] = std::numbers::pi / 4.0 * (1.0 + few.nodes[j]);
        }
        const GaussLegendre rule = gauss_legendre(static_cast<int>(points));
        for (std::size_t q = 0; q < points; ++q) {
            const double y = 0.5 * (1.0 + rule.nodes[q]);
            const double own = std::numbers::pi / 2.0 * y * y;
            const double s = sine(own);
            past[q] = static_cast<float>(s * s);
            weight[q] =
                static_cast<float>(rule.weights[q] * std::numbers::pi * y * s * cosine(own));
            for (std::size_t j = 0; j < wide; ++j) {
                double share = 1.0;
                for (std::size_t m = 0; m < wide; ++m) {
                    share *= m == j ? 1.0 : (own - angle[m]) / (angle[j] - angle[m]);
                }
                from[j][q] = static_cast<float>(share);
            }
        }
    }
    // At sixteen of the points, the first of which is `start`.
    [[nodiscard]] Wide between(const Wide& at_last_points, const std::size_t start) const {
        Wide sum_{};
        for (std::size_t j = 0; j < wide; ++j) {
            sum_ += at_last_points[j] * load_vector<Wide>(&from[j][start]);
        }
        return sum_;
    }
};
inline const CloserPoints closer_points;

// --- The curve -----------------------------------------------------------------------------------

// The curve of shared_curve.hpp, which explains it, for any number type. The rate has to be above
// the borrow cost, so what waiting costs is simply their difference. With a borrow cost, that moves
// the curve by up to 0.005 standard deviations.
//
// Either one option has sixteen times to expiry, and `Input` is the type of a single number. Or
// sixteen options with different volatilities have the same time, and `Input` is a vector.
template <class Vector, class Input>
class LateCurve {
   public:
    template <class Rate>
    LateCurve(const Input& volatility, const Input& per_volatility, const Rate& rate,
              const float borrow, const float life)
        : volatility_(volatility),
          interest_(rate * per_volatility),
          lost_(borrow * per_volatility),
          growth_(borrow * volatility * reciprocal(Rate(rate - borrow))) {
        const Input cost = (rate - borrow) * per_volatility;
        const auto ratio = (borrow + 1e-30F) * reciprocal(rate);
        if constexpr (sizeof(typename jet::TraitsOf<Input>::Value) == sizeof(float)) {
            // One vector is enough for all logarithms.
            Vector numbers = as<Vector>(1.0F);
            numbers = with(numbers, 0U, cost);
            numbers = with(numbers, 1U, as<Input>(ratio));
            numbers = with(numbers, 2U, as<Input>(life));
            const Vector logs = quick_logarithm(numbers);
            log_cost_ = at_place(logs, 0U);
            log_ratio_ = at_place(logs, 1U);
            log_root_of_life = 0.5F * jet::value(logs)[2];
        } else {
            log_cost_ = quick_logarithm(cost);
            log_ratio_ = quick_logarithm(as<Input>(ratio));
        }
    }

    float log_root_of_life = 0.0F;  // only for a single option

    // ln(strike / boundary) in units of the volatility, at times to expiry with these square roots
    // and with these logarithms of the square roots.
    template <class Time>
    [[nodiscard]] auto gaps(const Time& root, const Time& log_root) const {
        using V = std::conditional_t<jet::TraitsOf<Time>::jet, Time, Vector>;
        const V interest = root * interest_;
        const V dividends = root * lost_;
        const V deviation = root * volatility_;
        const V centre = (deviation * 0.1294F + 0.5055F) +
                         (interest * 0.3138F + dividends * (dividends * 0.0371F - 0.2876F));
        const V excess = deviation * ((deviation * 0.0199F + 0.0538F) +
                                      (interest * 0.0991F + dividends * 0.4683F));
        const V stretch = excess + 1.0F;
        const V growth = root * growth_;
        const V log_growth = growth * (growth + 6.0F) * reciprocal(V(growth * 4.0F + 6.0F));
        const V log_cost = at_most(
            at_least(V((log_root + log_cost_) + log_growth), all<Wide>(-10.0)), all<Wide>(1.5));
        const V level =
            (0.5599F - log_cost * 0.3533F) + log_cost * log_cost * (log_cost * 0.0030F + 0.0285F);
        const V later = level * (1.0F - excess) - centre;
        const V above = log_ratio_ * reciprocal(deviation) - later;
        const V share = at_most(at_least(V(above * (1.0F / 6.0F) + 0.5F), Wide{}), all<Wide>(1.0));
        const V start = (later + at_least(V(above - 3.0F), Wide{})) +
                        share * share * (share * (6.0F - 3.0F * share));

        const V guess = start + centre;
        const V x = guess * stretch;
        const V w = reciprocal(V(x + 0.2F));
        const V square = w * w;
        constexpr std::array<float, 5> t{0.0571F, -0.1000F, 1.0268F, -0.5547F, 0.2057F};
        const V factor = (t[0] + w * t[1]) + square * ((t[2] + w * t[3]) + square * t[4]);
        const V change =
            square * ((t[1] + w * (2.0F * t[2])) + square * (3.0F * t[3] + w * (4.0F * t[4])));
        const V steepness = x * factor + change;
        const V density = falling_exponential(V(x * x * -0.5F));
        const V lost = dividends * quick_exponential(V(-(deviation * start)));
        const V value = (interest - lost) - density * factor;
        const V first = deviation * lost + stretch * density * steepness;
        const V second = -(deviation * deviation * lost) -
                         stretch * stretch * density * (x * (steepness + change) - factor);
        const V step =
            2.0F * value * first * reciprocal(V((2.0F * first * first - value * second) + 1e-36F));
        return root * at_least(V(guess - step), Wide(jet::value(guess) * 0.5F));
    }

   private:
    Input volatility_;
    Input interest_;
    Input lost_;
    Input growth_;
    Input log_cost_;
    Input log_ratio_;
};

// --- Between two times ---------------------------------------------------------------------------

// The same between two times to expiry, as a polynomial in the fourth root of the time. With six
// terms, that is almost exact.
inline constexpr std::size_t late_terms = 6;

// The places between -1 and 1 at which the polynomial is exact, and how its terms follow from the
// values there. The first and the last place are -1 and 1.
struct LatePlaces {
    alignas(64) std::array<float, wide> place{};  // behind the six, the first one again
    alignas(64) std::array<std::array<float, wide>, late_terms> term{};  // [place][term]
    LatePlaces() {
        std::array<double, late_terms> node{};
        for (std::size_t k = 0; k < late_terms; ++k) {
            const double angle = std::numbers::pi / (2.0 * static_cast<double>(late_terms));
            const double own = static_cast<double>(2U * k + 1U) * angle;
            const double c =
                own < std::numbers::pi / 2.0 ? cosine(own) : -cosine(std::numbers::pi - own);
            node[k] = -c / cosine(angle);
        }
        for (std::size_t k = 0; k < wide; ++k) {
            place[k] = static_cast<float>(node[k < late_terms ? k : 0U]);
        }
        for (std::size_t j = 0; j < late_terms; ++j) {
            // The polynomial that is 1 at place j and 0 at the others.
            std::array<double, late_terms + 1U> powers{1.0};
            for (std::size_t m = 0; m < late_terms; ++m) {
                if (m == j) {
                    continue;
                }
                const double scale = 1.0 / (node[j] - node[m]);
                for (std::size_t k = late_terms; k > 0U; --k) {
                    powers[k] = (powers[k - 1U] - node[m] * powers[k]) * scale;
                }
                powers[0] *= -node[m] * scale;
            }
            for (std::size_t k = 0; k < late_terms; ++k) {
                term[j][k] = static_cast<float>(powers[k]);
            }
        }
    }
};
inline const LatePlaces late_places;

// The two times, by their fourth roots.
struct LateRange {
    LateRange(const float shortest, const float longest) {
        const float low = std::sqrt(std::sqrt(shortest));
        const float high = std::sqrt(std::sqrt(longest));
        half = 0.5F * (high - low);
        middle = 0.5F * (high + low);
        per_length = 1.0F / half;
        shift = -(middle * per_length);
    }
    // The fourth root of the time that belongs to a place between -1 and 1.
    template <class V>
    [[nodiscard]] V at(const V& place) const {
        return middle + half * place;
    }
    float half;
    float middle;
    float per_length;
    float shift;
};

template <class V>
struct LatePolynomial {
    std::array<V, late_terms> term;
    float per_length;
    float shift;

    template <class Time>
    [[nodiscard, gnu::always_inline]] V operator()(const Time& time) const {
        const Time root = time * reciprocal_root(time);
        return at_scaled(Time((root * reciprocal_root(root)) * per_length + shift));
    }
    // At a fourth root that was scaled to between -1 and 1.
    template <class Place>
    [[nodiscard, gnu::always_inline]] V at_scaled(const Place& x) const {
        const Place square = x * x;
        return (term[0] + x * term[1]) +
               square * ((term[2] + x * term[3]) + square * (term[4] + x * term[5]));
    }
    // How fast it changes with the time.
    [[nodiscard]] V slope_at(const Wide time) const {
        const Wide fourth = square_root(square_root(time));
        const Wide x = fourth * per_length + shift;
        const Wide square = x * x;
        return (0.25F * per_length * fourth * reciprocal(time)) *
               ((term[1] + x * (2.0F * term[2])) +
                square * ((3.0F * term[3] + x * (4.0F * term[4])) + square * (5.0F * term[5])));
    }
    // The same at the shortest time.
    [[nodiscard]] V slope_at_shortest(const float shortest) const {
        const float per_time = 0.25F * per_length * std::sqrt(std::sqrt(shortest)) / shortest;
        return per_time *
               ((term[1] - 2.0F * term[2]) + ((3.0F * term[3] - 4.0F * term[4]) + 5.0F * term[5]));
    }
    // At the longest time, and how fast it changes with the time there.
    [[nodiscard]] V at_longest() const {
        return (term[0] + term[1]) + ((term[2] + term[3]) + (term[4] + term[5]));
    }
    [[nodiscard]] V slope_at_longest(const float longest) const {
        const float per_time = 0.25F * per_length * std::sqrt(std::sqrt(longest)) / longest;
        return per_time *
               ((term[1] + 2.0F * term[2]) + ((3.0F * term[3] + 4.0F * term[4]) + 5.0F * term[5]));
    }
};

// The curve of one option as such a polynomial.
template <class Vector, class Input>
[[nodiscard]] inline LatePolynomial<Vector> late_polynomial(const LateCurve<Vector, Input>& curve,
                                                            const float shortest,
                                                            const float longest) {
    const LateRange range(shortest, longest);
    const Wide fourth = range.at(load_vector<Wide>(late_places.place.data()));
    const Vector values = curve.gaps(Wide(fourth * fourth), Wide(2.0F * quick_logarithm(fourth)));
    const Vector terms = part_by_part(values, [](const Wide part) {
        Wide sum_{};
        for (std::size_t j = 0; j < late_terms; ++j) {
            sum_ += take(part, WideBits{} + static_cast<std::int32_t>(j)) *
                    load_vector<Wide>(late_places.term[j].data());
        }
        return sum_;
    });
    LatePolynomial<Vector> result;
    for (std::size_t k = 0; k < late_terms; ++k) {
        result.term[k] = take(terms, WideBits{} + static_cast<std::int32_t>(k));
    }
    result.per_length = range.per_length;
    result.shift = range.shift;
    return result;
}

}  // namespace dp::fast
