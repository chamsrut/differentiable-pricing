// What a put is worth if nobody exercises it before the first ex-date: the means in it against
// numerical integrals, and the whole value against its definition and against the solver.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../apps/exact_boundary.hpp"
#include "check.hpp"
#include "dividend_problems.hpp"
#include "dp/fast/math.hpp"
#include "error_sizes.hpp"

namespace {

using dp::fast::DividendProblem;
using dp::fast::DividendPut;
using dp::fast::Wide;

[[nodiscard]] double density(const double x) {
    return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::acos(-1.0));
}
// The integral of f from `low` to `high`.
template <class Function>
[[nodiscard]] double integral(const double low, const double high, const Function& f) {
    static const dp::fast::GaussLegendre rule = dp::fast::gauss_legendre(16);
    constexpr int pieces = 48;
    const double half = 0.5 * (high - low) / pieces;
    double sum = 0.0;
    for (int piece = 0; piece < pieces; ++piece) {
        for (std::size_t j = 0; j < rule.nodes.size(); ++j) {
            sum += half * rule.weights[j] * f(low + half * (2.0 * piece + 1.0 + rule.nodes[j]));
        }
    }
    return sum;
}

// --- The parts -----------------------------------------------------------------------------------

void polynomials_go_through_their_points() {
    using dp::fast::waiting_points;
    using dp::fast::WaitingPoints;
    const auto check = [](const dp::fast::Polynomials& all, const std::size_t side,
                          const std::size_t count, const std::string& name) {
        for (std::size_t own = 0; own < dp::fast::wide; ++own) {
            const bool counts = own >= side && own < side + count;
            for (std::size_t at = side; at < side + count; ++at) {
                const auto x = static_cast<float>(WaitingPoints::distance[at]);
                const float value =
                    all.constant[own] +
                    x * (all.first[own] + x * (all.second[own] + x * all.third[own]));
                expect_near(static_cast<double>(value), counts && at == own ? 1.0 : 0.0, 2e-5,
                            name + ", polynomial " + std::to_string(own));
            }
        }
    };
    constexpr std::size_t each = WaitingPoints::each;
    check(waiting_points.all_below, 0U, each, "below");
    check(waiting_points.line_below, 0U, 2U, "line below");
    check(waiting_points.only_b, 0U, 1U, "only b");
    check(waiting_points.all_above, each, each, "above");
}

void means_of_polynomials_match_their_definition() {
    using Number = dp::fast::SpotNumber<true, Wide>;
    // One polynomial for each power, and one with all of them.
    dp::fast::Polynomials factors;
    factors.constant = Wide{1.0F, 0.0F, 0.0F, 0.0F, 1.0F};
    factors.first = Wide{0.0F, 1.0F, 0.0F, 0.0F, -2.0F};
    factors.second = Wide{0.0F, 0.0F, 1.0F, 0.0F, 0.75F};
    factors.third = Wide{0.0F, 0.0F, 0.0F, 1.0F, -0.125F};
    for (double z = -5.0; z < 6.0; z += 0.1) {
        const Number found = dp::fast::means_of(
            factors, Number{Wide{} + static_cast<float>(z), {Wide{} + 1.0F}, {}});
        for (std::size_t k = 0; k < 5U; ++k) {
            // Of a function of u and its first two derivatives in z, by those of the density.
            const auto mean = [&](const auto& of_density) {
                return integral(0.0, 16.0, [&](const double u) {
                    const auto of = [&](const Wide& x) { return static_cast<double>(x[k]); };
                    return (of(factors.constant) +
                            u * (of(factors.first) +
                                 u * (of(factors.second) + u * of(factors.third)))) *
                           density(u - z) * of_density(u - z);
                });
            };
            const std::string name = "polynomial " + std::to_string(k) + " at " + std::to_string(z);
            const double tolerance = 5e-6 * (1.0 + std::pow(std::max(z, 0.0), 3));
            expect_near(static_cast<double>(found.value[k]), mean([](double) { return 1.0; }),
                        tolerance, name);
            expect_near(static_cast<double>(found.spot[0][k]), mean([](double x) { return x; }),
                        tolerance, name + ", first derivative");
            expect_near(static_cast<double>(found.spot[1][k]),
                        mean([](double x) { return x * x - 1.0; }), tolerance,
                        name + ", second derivative");
        }
    }
}

void the_mean_of_a_fall_matches_its_definition() {
    using Spot = dp::fast::DatedSpotNumber<true, float>;
    using Dated = dp::fast::DatedNumber<true, float>;
    for (const double steepness : {0.02, 0.3, 1.0, 2.5, 7.0, 40.0}) {
        for (double z = -6.0; z < 6.0; z += 0.1) {
            const Spot found = dp::fast::mean_of_fall<true>(
                Spot{static_cast<float>(z), {1.0F, 0.0F}, {}},
                Dated{static_cast<float>(steepness), {}, {0.0F, 0.0F, 1.0F}});
            const auto mean = [&](const auto& factor) {
                return integral(0.0, 12.0 / std::max(steepness, 1.0), [&](const double x) {
                    return factor(x) * std::exp(-steepness * x) * density(z + x);
                });
            };
            const double value = mean([](const double) { return 1.0; });
            const double slope = steepness * value - density(z);
            const std::string name =
                "steepness " + std::to_string(steepness) + " at " + std::to_string(z);
            expect_near(static_cast<double>(found.value), value, 2e-6 + 5e-5 * value, name);
            expect_near(static_cast<double>(found.spot[0]), slope, 1e-5 + 2e-4 * std::abs(slope),
                        name + ", slope");
            expect_near(static_cast<double>(found.others[dp::fast::date_input]),
                        mean([](const double x) { return -x; }), 1e-5 + 2e-4 * value,
                        name + ", by the steepness");
        }
    }
}

// --- The whole value -----------------------------------------------------------------------------

// A problem from the range that the pricer promises, with its exact solution.
struct Solved {
    std::string name;
    DividendProblem problem;
    DividendPut solution;
    double next;  // from the first ex-date to the next one, or to expiry

    [[nodiscard]] double first() const { return problem.dividends[0].ex_time; }
    // The log of the boundary right after the first ex-date.
    [[nodiscard]] double log_boundary() const { return solution.log_boundary(1, next); }
    [[nodiscard]] bool may_exercise_after_first() const {
        return log_boundary() > lowest_log_boundary;
    }
    [[nodiscard]] bool may_exercise_today() const {
        return solution.log_boundary(0, first()) > lowest_log_boundary;
    }
    // Standard deviations of the stock until the first ex-date.
    [[nodiscard]] double deviation() const { return problem.volatility * std::sqrt(first()); }
    // The spot today for which the top of the exercise region right before the ex-date is so many
    // standard deviations above the middle of the log of the stock.
    [[nodiscard]] double spot_at(const double z) const {
        const double level = std::log(std::exp(log_boundary()) + problem.dividends[0].amount);
        return std::exp(level - (problem.rate - problem.yield) * first() -
                        (z - 0.5 * deviation()) * deviation());
    }
    // In units of the strike, with a boundary that is a little wrong.
    [[nodiscard]] double value_of_waiting(const double spot, const double move) const {
        const auto put = with_exact_boundary(problem, solution, spot, move);
        return spot * put.parts(ExactBoundary{solution, -std::log(spot), move}).waiting.value;
    }
    [[nodiscard]] double plan(const double spot) const {
        return (1.0 + problem.dividends[0].amount) * std::exp(-problem.rate * first()) -
               spot * std::exp(-problem.yield * first());
    }
};
[[nodiscard]] const std::vector<Solved>& solved() {
    static const std::vector<Solved> all = [] {
        DividendRequest request = random_problems(1'000'000);  // no corners
        request.range.less_borrow_cost = true;
        std::vector<Solved> found;
        for (std::uint64_t row = 1; row <= 500; ++row) {
            const DividendProblem problem = sample_row(request, row).problem;
            const auto& dividends = problem.dividends;
            if (dividends.empty()) {
                continue;
            }
            const double next = dividends.size() > 1U ? dividends[1].ex_time : problem.maturity;
            found.push_back({"row " + std::to_string(row), problem,
                             DividendPut(problem, dp::fast::dividend_put_labels),
                             next - dividends[0].ex_time});
        }
        return found;
    }();
    return all;
}
constexpr std::array moves{-0.001, 0.001};

// With one dividend, the put after its ex-date has none. So this can put the value of waiting
// together from prices of that put. dividend_waiting.hpp defines it.
void waiting_matches_its_definition() {
    Errors errors;
    Errors gains;
    for (const Solved& one : solved()) {
        const DividendProblem& problem = one.problem;
        if (problem.dividends.size() > 1U) {
            continue;
        }
        const double amount = problem.dividends[0].amount;
        const DividendProblem left{problem.rate, problem.yield, problem.volatility, one.next, {}};
        const DividendPut solution(left, dp::fast::dividend_put_labels);
        for (const double move : moves) {
            const double boundary = std::exp(one.log_boundary() + move);
            const auto gain = [&](const double stock) {
                return 1.0 - stock - price_with_exact_boundary(left, solution, stock, move);
            };
            const double missing = gain(boundary);
            const double steepness =
                std::sqrt(one.first() / one.next) / static_cast<double>(dp::fast::waiting_width);
            for (const double z : {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0}) {
                const double spot = one.spot_at(z);
                // Further away, the pricer needs less and less of this.
                if (spot < 0.5 || spot > 2.0 ||
                    -z * std::sqrt(one.first() / (one.first() + one.next)) >
                        static_cast<double>(dp::fast::waiting_fades)) {
                    continue;
                }
                // How much more waiting is worth than the plan. The variable is how many standard
                // deviations the stock is above the top of the exercise region.
                const double top = z + move * boundary / (boundary + amount) / one.deviation();
                const auto stock_at = [&](const double x) {
                    return (boundary + amount) * std::exp(one.deviation() * x) - amount;
                };
                const double extra = integral(0.0, 9.0, [&](const double x) {
                    return (missing * std::exp(-steepness * x) - gain(stock_at(x))) *
                           density(top + x);
                });
                const double discount = std::exp(-problem.rate * one.first());
                const double found = one.value_of_waiting(spot, move) - one.plan(spot);
                errors.add((found - discount * extra) / spot);
                gains.add(missing / spot);
            }
        }
    }
    expect_true(errors.count() > 1500U, "enough prices");
    expect_near(errors.most_of(0.99), 0.0, 5e-7, "value of waiting");
    expect_near(errors.largest(), 0.0, 2e-6, "value of waiting, largest error");
    // Without these gains, the plain formula would be right.
    expect_true(gains.most_of(0.9) > 1e-4, "a boundary that is a little wrong matters");
}

// With the exact boundary, a price is that of the solver. That includes the worst corner of the
// promised range: two yearly dividends, as large as it allows.
void an_exact_boundary_gives_exact_prices() {
    const DividendProblem corner{0.005, 0.0025, 0.05, 2.0007, {{1.0, 0.00175}, {2.0, 0.00175}}};
    std::vector<Solved> all = solved();
    all.push_back({"corner", corner, DividendPut(corner, dp::fast::dividend_put_labels), 1.0});
    Errors errors;
    for (const Solved& one : all) {
        for (double spot = 0.5; spot < 1.3; spot += 0.02) {
            if (!one.solution.exercised(spot) && one.may_exercise_after_first()) {
                const double found = price_with_exact_boundary(one.problem, one.solution, spot);
                errors.add((found - one.solution.at(spot).price) / spot);
            }
        }
    }
    expect_true(errors.count() > 10'000U, "enough prices");
    expect_near(errors.rmse(), 0.0, 6e-7, "RMSE");
    expect_near(errors.largest(), 0.0, 2e-5, "largest error");
}

// A boundary that is a little wrong bends the plain formula the wrong way, but not the value of
// waiting.
void waiting_is_convex() {
    int lines = 0;
    for (const Solved& one : solved()) {
        if (!one.may_exercise_after_first()) {
            continue;
        }
        for (const double move : moves) {
            std::vector<double> spots;
            std::vector<double> values;
            for (double z = -4.0; z < 5.0; z += 0.05) {
                const double spot = one.spot_at(-z);
                if (spot > 0.5 && spot < 2.0) {
                    spots.push_back(spot);
                    values.push_back(one.value_of_waiting(spot, move));
                }
            }
            lines += spots.size() > 2U ? 1 : 0;
            for (std::size_t k = 1; k + 1U < spots.size(); ++k) {
                const double share = (spots[k] - spots[k - 1U]) / (spots[k + 1U] - spots[k - 1U]);
                const double chord = values[k - 1U] + share * (values[k + 1U] - values[k - 1U]);
                expect_true(values[k] < chord + 1e-7 * spots[k],
                            one.name + ", spot " + std::to_string(spots[k]));
            }
        }
    }
    expect_true(lines > 700, "enough lines");
}

// If it is almost certain that someone exercises right after the ex-date, the price does not depend
// on the boundary. The plain formula would change some of these prices by more than 1e-4.
void a_wrong_boundary_hardly_matters() {
    int puts = 0;
    for (const Solved& one : solved()) {
        for (const double z : {5.0, 8.0}) {
            const double spot = one.may_exercise_after_first() ? one.spot_at(z) : 0.0;
            if (spot < 0.5 || spot > 2.0) {
                continue;
            }
            ++puts;
            const double expected =
                one.may_exercise_today() ? one.plan(spot) : one.solution.at(spot).price;
            for (const double move : {-0.003, 0.0, 0.003}) {
                expect_near(one.value_of_waiting(spot, move) / spot, expected / spot, 5e-8,
                            one.name + ", spot " + std::to_string(spot));
            }
        }
    }
    expect_true(puts > 300, "enough puts");
}

// If the boundary is too low, the value right after the ex-date falls below what exercise pays
// there. But everyone can plan to exercise at that time, so waiting is never worth less than that.
void waiting_is_worth_at_least_the_plan() {
    int puts = 0;
    int as_planned = 0;
    for (const Solved& one : solved()) {
        if (!one.may_exercise_after_first()) {
            continue;
        }
        for (double z = -1.0; z < 3.9; z += 0.1) {  // From 4 on, there is only the plan.
            const double spot = one.spot_at(z);
            if (spot < 0.5 || spot > 2.0) {
                continue;
            }
            const double more = one.value_of_waiting(spot, -0.05) - one.plan(spot);
            expect_true(more > -1e-9, one.name + ", spot " + std::to_string(spot));
            ++puts;
            as_planned += more < 1e-9 ? 1 : 0;
        }
    }
    expect_true(puts > 10'000, "enough puts");
    expect_true(as_planned > puts / 10, "the plan is often the better choice");
}

// Far outside its range, a network may return a boundary far above the strike. Then nothing is
// corrected. Without a borrow cost, the plain formula is never below the European price.
void a_boundary_without_sense_corrects_nothing() {
    int puts = 0;
    for (const Solved& one : solved()) {
        if (!one.may_exercise_after_first() || one.problem.yield > 0.0) {
            continue;
        }
        for (const double spot : {0.7, 1.0, 1.4, 1.9}) {
            const auto put = with_exact_boundary(one.problem, one.solution, spot, 1.5);
            const double found = one.value_of_waiting(spot, 1.5) / spot;
            expect_true(found > put.european().value - 1e-7,
                        one.name + ", spot " + std::to_string(spot));
            ++puts;
        }
    }
    expect_true(puts > 300, "enough puts");
}

}  // namespace

int main() {
    return run_tests({
        {"polynomials_go_through_their_points", polynomials_go_through_their_points},
        {"means_of_polynomials_match_their_definition",
         means_of_polynomials_match_their_definition},
        {"the_mean_of_a_fall_matches_its_definition", the_mean_of_a_fall_matches_its_definition},
        {"waiting_matches_its_definition", waiting_matches_its_definition},
        {"an_exact_boundary_gives_exact_prices", an_exact_boundary_gives_exact_prices},
        {"waiting_is_convex", waiting_is_convex},
        {"a_wrong_boundary_hardly_matters", a_wrong_boundary_hardly_matters},
        {"waiting_is_worth_at_least_the_plan", waiting_is_worth_at_least_the_plan},
        {"a_boundary_without_sense_corrects_nothing", a_boundary_without_sense_corrects_nothing},
    });
}
