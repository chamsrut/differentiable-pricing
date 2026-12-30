// The parts of the pricers for cash dividends: sums over the dividends, the start curves of the
// exercise boundary, and the points of the integrals.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "../src/dividend_curves.hpp"
#include "../src/dividend_dates.hpp"
#include "../src/dividend_formula.hpp"
#include "../src/dividend_shape.hpp"
#include "../src/late_boundary.hpp"
#include "../src/shared_curve.hpp"
#include "../src/unit_put.hpp"
#include "check.hpp"

namespace {

using dp::CashDividend;
using dp::fast::all;
using dp::fast::DividendDates;
using dp::fast::ExpiryTerms;
using dp::fast::Wide;
using dp::fast::wide;

[[nodiscard]] double normal_cdf(const double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
[[nodiscard]] double normal_pdf(const double x) {
    return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::acos(-1.0));
}

// --- Sums over dividends -------------------------------------------------------------------------

// The value of the dividends from `begin` to `end`, their mean ex-date, and the sum over pairs of
// one of them and one of all before `count` of the value of the latter and the earlier ex-date.
struct Group {
    double value = 0.0;
    double date = 0.0;
    double pairs = 0.0;
};
struct Reference {
    std::vector<double> value;
    std::vector<double> date;

    [[nodiscard]] Group group(const std::size_t begin, const std::size_t end,
                              const std::size_t count) const {
        Group result;
        for (std::size_t j = begin; j < end; ++j) {
            result.value += value[j];
            result.date += value[j] * date[j];
            for (std::size_t k = 0; k < count; ++k) {
                result.pairs += value[j] * value[k] * std::min(date[j], date[k]);
            }
        }
        if (end > begin) {
            result.date /= result.value;
        }
        return result;
    }
};

void sums_over_dividends() {
    std::mt19937 random(5);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (std::size_t count = 1; count <= dp::fast::most_dividends; ++count) {
        std::vector<CashDividend> dividends;
        double date = 0.0;
        for (std::size_t j = 0; j < count; ++j) {
            date += 0.05 + 0.3 * uniform(random);
            dividends.push_back({date, 0.001 + 0.02 * uniform(random)});
        }
        const double spot = 0.8;
        const ExpiryTerms terms{0.05, 0.01, date + 0.2, dividends};
        const DividendDates<false> dates(terms, 1.0 / spot);
        Reference exact;
        for (const auto& [ex_time, amount] : dividends) {
            exact.value.push_back(amount / spot * std::exp(-0.04 * ex_time));
            exact.date.push_back(ex_time);
        }
        const std::string name = std::to_string(count) + " dividends, ";
        const auto near = [&](const float found, const double expected, const char* const what) {
            expect_near(found, expected, 3e-6 * std::abs(expected) + 1e-9, name + what);
        };
        const auto groups = dates.earlier();
        for (std::size_t i = 0; i <= count; ++i) {
            const Group before = exact.group(0, i, i);
            near(dates.paid[i], before.value, "value before a period");
            near(dates.dates[i], before.date * before.value, "dates before a period");
            near(dates.pairs[i], before.pairs, "pairs before a period");
            const std::array<std::size_t, 4> edge{
                0U, static_cast<std::size_t>(dp::fast::group_edges.by_count[0][i]),
                static_cast<std::size_t>(dp::fast::group_edges.by_count[1][i]), i};
            for (std::size_t g = 0; g < dp::fast::most_groups; ++g) {
                expect_true(edge[g] <= edge[g + 1U], name + "groups in order");
                if (edge[g] == edge[g + 1U]) {
                    near(groups.value[g][i], 0.0, "an empty group");
                    continue;
                }
                const Group own = exact.group(edge[g], edge[g + 1U], i);
                double overlap = 0.0;
                for (std::size_t k = 0; k < i; ++k) {
                    // Dividends of the same group: their own pairs, and otherwise the mean date.
                    const bool same = k >= edge[g] && k < edge[g + 1U];
                    overlap += same ? 0.0 : exact.value[k] * std::min(own.date, exact.date[k]);
                }
                Reference inside{{exact.value.begin() + static_cast<std::ptrdiff_t>(edge[g]),
                                  exact.value.begin() + static_cast<std::ptrdiff_t>(edge[g + 1U])},
                                 {exact.date.begin() + static_cast<std::ptrdiff_t>(edge[g]),
                                  exact.date.begin() + static_cast<std::ptrdiff_t>(edge[g + 1U])}};
                const std::size_t size = edge[g + 1U] - edge[g];
                overlap += inside.group(0, size, size).pairs / own.value;
                near(groups.value[g][i], own.value, "value of a group");
                near(groups.date[g][i], own.date, "date of a group");
                near(groups.overlap[g][i], overlap, "overlap of a group");
            }
        }
        // The period before expiry has the same groups in other places.
        const auto last = dates.at_expiry();
        for (std::size_t g = 0; g < dp::fast::most_groups; ++g) {
            near(last.value[g], groups.value[g][count], "value of a group at expiry");
            near(last.date[g], groups.date[g][count], "date of a group at expiry");
            near(last.overlap[g], groups.overlap[g][count], "overlap of a group at expiry");
        }
        near(dates.all_paid, exact.group(0, count, count).value, "value of all dividends");
        near(dates.life, 0.2, "time after the last ex-date");
    }
}

// --- The curve of a period -----------------------------------------------------------------------

// The curve in double precision between its stored values, which are floats.
[[nodiscard]] double curve_at(const double place) {
    return dp::fast::shape::at(all<Wide>(place)).b[0];
}
[[nodiscard]] double theta_at(const double place) {
    const double b = curve_at(place);
    return 1.0 + 0.02 * (std::exp(place - 0.6 * b) - 1.0);
}

// The equation in dividend_shape.hpp without a borrow cost, at the time that belongs to a place. It
// is what waiting costs, less what it gains.
struct Equation {
    double value;
    double slope;   // with b. On the curve, this is zero, too.
    double change;  // of the slope with b
};
[[nodiscard]] Equation equation(const double place) {
    const double theta = theta_at(place);
    const double b = curve_at(place);
    const double root = std::sqrt(theta);
    const double x = b / root;
    Equation result{1.0 - theta + theta * ((x * x + 1.0) * normal_cdf(x) + x * normal_pdf(x)),
                    2.0 * root * (x * normal_cdf(x) + normal_pdf(x)), 2.0 * normal_cdf(x)};
    // The integral over earlier times, in the root of the distance of the places. Below -14, the
    // curve is so far away that nothing counts.
    static const dp::fast::GaussLegendre rule = dp::fast::gauss_legendre(200);
    const double longest = std::sqrt(place + 14.0);
    for (std::size_t q = 0; q < rule.nodes.size(); ++q) {
        const double y = 0.5 * longest * (1.0 + rule.nodes[q]);
        const double there = place - y * y;
        const double b_there = curve_at(there);
        const double steepness = dp::fast::shape::at(all<Wide>(there)).slope[0];
        const double length = 0.02 * std::exp(there - 0.6 * b_there) * (1.0 - 0.6 * steepness) *
                              longest * rule.weights[q] * y;
        const double left = std::sqrt(std::max(theta - theta_at(there), 1e-14));
        const double d = (b_there - b) / left;
        result.value += length * normal_cdf(d);
        result.slope -= length * normal_pdf(d) / left;
        result.change -= length * d * normal_pdf(d) / (left * left);
    }
    return result;
}

void the_stored_curve_solves_its_equation() {
    for (const double place : {-2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0}) {
        const auto [value, slope, change] = equation(place);
        const std::string name = "at the place " + std::to_string(place);
        expect_near(value / theta_at(place), 0.0, 5e-6, name);
        expect_near(slope / change, 0.0, 1e-4, "error of b " + name);
    }
}

void places_on_the_curve_are_found() {
    for (double place = -2.0; place < 10.5; place += 0.37) {
        const std::string name = "the place " + std::to_string(place);
        const double log_zeta = std::log(theta_at(place) - 1.0);
        if (log_zeta > static_cast<double>(dp::fast::shape::lowest_log)) {
            expect_near(dp::fast::shape::place_of(all<Wide>(log_zeta))[0], place, 2e-3, name);
        }
        const Wide b = all<Wide>(curve_at(place));
        expect_near(dp::fast::shape::roughly_where(b)[0], place, 0.3, name + ", roughly");
        // Close to the top, the curve is flat. So this compares its values.
        expect_near(curve_at(dp::fast::shape::where(b)[0]), curve_at(place), 0.01, name + ", b");
    }
}

// With a borrow cost, the integrals begin where the start curve has come down by some depth. They
// may only leave out what makes no difference.
void places_far_down_the_curve_are_found() {
    // How far the curve has come down, in units of the deviation. See dividend_shape.hpp.
    const auto depth_at = [](const double tilt, const double place) {
        const double zeta = theta_at(place) - 1.0;
        return (-curve_at(place) - zeta / tilt) / (1.0 + zeta);
    };
    for (const double tilt : {1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 2.0}) {
        for (const double depth : {0.03, 0.3, 1.0, 3.0, 10.0, 30.0}) {
            double low = -25.0;
            double high = 11.0;
            while (high - low > 1e-6) {
                const double middle = 0.5 * (low + high);
                (depth_at(tilt, middle) > depth ? low : high) = middle;
            }
            const double place = dp::fast::shape::where_down(all<Wide>(tilt), all<Wide>(depth))[0];
            const std::string name = "log10 of tilt " + std::to_string(std::log10(tilt)) +
                                     ", depth " + std::to_string(depth);
            // The time in between, compared with that from where exercise stops paying to the
            // ex-date.
            const double time = theta_at(place) - theta_at(low);
            expect_true(place < low + 0.05 || time < 2e-3, name + ": too much is left out");
            expect_true(place > low - 1.0, name + ": far too low");
        }
    }
}

// The beginning of a period is where the time to its ex-date is its length.
void periods_begin_at_the_right_place() {
    std::mt19937 random(6);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    int periods = 0;
    for (int problem = 0; problem < 500; ++problem) {
        const double rate = 0.005 + 0.09 * uniform(random);
        const double borrow = 0.6 * rate * uniform(random);
        std::vector<CashDividend> dividends;
        double date = 0.0;
        for (std::size_t j = 0; j < dp::fast::most_dividends; ++j) {
            const double length = 0.01 + 0.24 * uniform(random);
            date += length;
            // Up to the interest on the strike.
            const double most = std::expm1(rate * length);
            dividends.push_back({date, std::max(0.0003, most * uniform(random))});
        }
        const ExpiryTerms terms{rate, borrow, date + 0.1, dividends};
        const DividendDates<false> dates(terms, 1.0);
        const Wide length = dates.to - dates.from;
        const dp::fast::Volatility<false> volatility(all<Wide>(0.05 + 0.6 * uniform(random)));
        dp::fast::PeriodCurve<false> curve;
        curve.find_waits(1.0F / dates.rate, dates.amount, length);
        const auto check = [&](const std::string& name) {
            for (std::size_t i = 0; i < dividends.size(); ++i) {
                if (curve.active[i] == 0) {
                    continue;
                }
                ++periods;
                const double place = curve.beginning.p[i];
                const double b = curve_at(place);
                const double time = static_cast<double>(curve.longer[i]) * theta_at(place) /
                                    (1.0 - static_cast<double>(curve.tilt[i]) * b);
                expect_near(time / static_cast<double>(length[i]), 1.0, 2e-5, name);
                expect_near(curve.beginning.b[i], b, 1e-5 * (1.0 - b), name + ", b");
                expect_near(curve.beginning.width[i], place - 0.6 * b + 0.05, 2e-5,
                            name + ", width");
            }
        };
        curve.begin(volatility, length);
        curve.add_late(Wide{}, Wide{});
        check("without a borrow cost");
        curve.after = all<Wide>(0.5 + 0.5 * uniform(random));
        curve.add_borrow_cost(dates, volatility);
        check("with a borrow cost");
    }
    expect_true(periods > 10'000, "most periods count");
}

// --- The boundary without dividends --------------------------------------------------------------

void the_late_curve_is_that_of_step_2() {
    using dp::fast::Vs;
    constexpr std::size_t half = dp::fast::elements<Vs>;
    const auto& points = dp::fast::last_points;
    for (const auto& [rate, borrow, volatility, life] :
         {std::array{0.05, 0.0, 0.2, 1.0}, std::array{0.05, 0.02, 0.2, 1.0},
          std::array{0.08, 0.04, 0.05, 0.003}, std::array{0.005, 0.001, 0.9, 1.2},
          std::array{0.003, 0.0, 0.4, 3.0}, std::array{0.08, 0.01, 0.06, 3.0}}) {
        const auto narrow = [](const double x) { return static_cast<float>(x); };
        const dp::fast::LateCurve<Wide, float> curve(narrow(volatility), narrow(1.0 / volatility),
                                                     narrow(rate), narrow(borrow), narrow(life));
        const float root = std::sqrt(narrow(life));
        const Wide found = curve.gaps(
            Wide(root * dp::fast::load_vector<Wide>(points.root.data())),
            Wide(curve.log_root_of_life + dp::fast::load_vector<Wide>(points.log_root.data())));
        const dp::fast::SharedCurve other(
            dp::fast::scaled(rate * life, borrow * life, volatility * std::sqrt(life)), false);
        const auto polynomial = dp::fast::late_polynomial(curve, narrow(0.05 * life), narrow(life));
        for (std::size_t first = 0; first < wide; first += half) {
            const Vs left = dp::fast::load_vector<Vs>(&points.root[first]);
            const Vs expected =
                other.gaps(left, dp::fast::reciprocal(left), dp::fast::logarithm(left));
            for (std::size_t k = 0; k < half; ++k) {
                const double gap = root * expected[k];
                // With a borrow cost, both are a little different.
                expect_near(found[first + k], gap, (borrow > 0.0 ? 5e-3 : 3e-6) * root,
                            "the curve of step 2");
                const double share = static_cast<double>(left[k]) * static_cast<double>(left[k]);
                if (share > 0.05) {
                    expect_near(polynomial(all<Wide>(share * life))[0], gap, 1e-3 * root,
                                "as a polynomial");
                }
            }
        }
        expect_near(polynomial.at_longest()[0], found[dp::fast::LastPoints::points], 1e-5, "today");
        const auto slope_at = [&](const double time) {
            const double shift = 0.1 * time;
            const auto at = [&](const double moved) {
                return static_cast<double>(polynomial(all<Wide>(moved))[0]);
            };
            return (at(time + shift) - at(time - shift)) / (2.0 * shift);
        };
        for (const double share : {0.05, 0.2, 0.5, 0.9}) {
            const double slope = slope_at(share * life);
            expect_near(polynomial.slope_at(all<Wide>(share * life))[0], slope,
                        0.02 * std::abs(slope), "slope of the polynomial");
        }
        const float shortest = polynomial.slope_at_shortest(narrow(0.05 * life))[0];
        const float longest = polynomial.slope_at_longest(narrow(life))[0];
        expect_near(polynomial.slope_at(all<Wide>(0.05 * life))[0], shortest,
                    1e-4 * std::abs(shortest), "slope at the shortest time");
        expect_near(polynomial.slope_at(all<Wide>(life))[0], longest, 1e-4 * std::abs(longest),
                    "slope at the longest time");
        // The slope from the points alone, without the polynomial.
        const Wide weights =
            dp::fast::load_vector<Wide>(dp::fast::slope_at_beginning.weight.data());
        const double from_points = dp::fast::total(Wide(found * weights)) / life;
        expect_near(from_points, longest, 0.02 * std::abs(from_points), "slope from the points");
    }
}

// --- Points --------------------------------------------------------------------------------------

template <class Function>
[[nodiscard]] double integral(const dp::fast::PointRule& rule, const Function& function) {
    double result = 0.0;
    for (std::size_t k = 0; k < rule.vectors * wide; ++k) {
        result += static_cast<double>(rule.weight[k]) * function(static_cast<double>(rule.node[k]));
    }
    return result;
}

void the_points_integrate() {
    const dp::fast::PointRules& rules = dp::fast::rules;
    for (const int power : {0, 1, 5, 11, 15}) {
        const auto function = [&](const double x) { return std::pow(x, power); };
        const double exact = 1.0 / (power + 1.0);
        // Eight points fill the vector twice, for two periods.
        expect_near(integral(rules.eight, function), 2.0 * exact, 4e-7, "eight points");
        expect_near(integral(rules.sixteen, function), exact, 2e-7, "sixteen points");
        expect_near(integral(rules.thirty_two, function), exact, 2e-7, "thirty-two points");
        expect_near(integral(rules.sixty_four, function), exact, 2e-7, "sixty-four points");
    }
    // These points are for functions that fall to zero before the end.
    const auto falling = [](const double x) { return std::exp(-18.0 * x * x); };
    const auto rising = [&](const double x) { return x * falling(x); };
    const double exact = 0.5 * std::sqrt(std::acos(-1.0) / 18.0);
    for (const auto* const rule : {&rules.even_sixteen, &rules.even_thirty_two}) {
        expect_near(integral(*rule, falling), exact, 1e-6, "even points");
        expect_near(integral(*rule, rising), 1.0 / 36.0, 1e-6, "even points, rising first");
    }
}

}  // namespace

int main() {
    return run_tests({
        {"sums_over_dividends", sums_over_dividends},
        {"the_stored_curve_solves_its_equation", the_stored_curve_solves_its_equation},
        {"places_on_the_curve_are_found", places_on_the_curve_are_found},
        {"places_far_down_the_curve_are_found", places_far_down_the_curve_are_found},
        {"periods_begin_at_the_right_place", periods_begin_at_the_right_place},
        {"the_late_curve_is_that_of_step_2", the_late_curve_is_that_of_step_2},
        {"the_points_integrate", the_points_integrate},
    });
}
