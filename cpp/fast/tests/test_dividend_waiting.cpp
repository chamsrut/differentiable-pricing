// What a put is worth if nobody exercises it before the first ex-date: the closed form for that
// against its definition and against the solver, and what it does to the pricer.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "../apps/exact_boundary.hpp"
#include "check.hpp"
#include "dividend_problems.hpp"

namespace {

using dp::fast::DividendProblem;
using dp::fast::DividendPut;

void the_mean_square_matches_its_definition() {
    using Number = dp::fast::SpotNumber<true, float>;
    // Further out, the normal density makes all of this worthless.
    for (double x = 0.0; x < 5.0; x += 0.02) {
        const double density = std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::acos(-1.0));
        const double chance = 0.5 * std::erfc(x / std::sqrt(2.0)) / density;
        const double mean = 1.0 - x * chance;
        const double square = (1.0 + x * x) * chance - x;
        const double slope = x * square - 2.0 * mean;
        const double second = square + x * slope - 2.0 * (x * mean - chance);
        const Number found = dp::fast::mean_square_above(Number{static_cast<float>(x), {1.0F}, {}});
        const std::string name = "above " + std::to_string(x);
        expect_near(found.value, square, 1e-4 * square, name);
        expect_near(found.spot[0], slope, 5e-4 * std::abs(slope), name + ", slope");
        expect_near(found.spot[1], second, 5e-3 * second, name + ", second derivative");
    }
}

// A problem from the range that the pricer promises, with its exact solution.
struct Solved {
    std::string name;
    DividendProblem problem;
    DividendPut solution;
    double left;  // from the first ex-date to the next one, or to expiry

    // The log of the boundary after a share of that time.
    [[nodiscard]] double log_boundary(const double share) const {
        return solution.log_boundary(1, left * (1.0 - share));
    }
    // Whether nobody exercises before the first ex-date, but someone does right after it.
    [[nodiscard]] bool waits() const {
        return !std::isfinite(solution.log_boundary(0, problem.dividends[0].ex_time)) &&
               std::isfinite(log_boundary(0.02));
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

// A spot, and how much more the put is worth there than the plan to exercise right after the first
// ex-date, in units of the strike.
struct Extra {
    double spot;
    double exact;
    double closed;
    double doubt;
    double own;  // the closed form with the numbers of the pricer. Only the slope differs.
};
// `place` says how far the top of the exercise region is above the middle of the log of the stock
// right before the ex-date, in standard deviations. Nothing for spots out of range, or if the
// closed form does not count.
[[nodiscard]] std::optional<Extra> extra_at(const Solved& solved, const double place) {
    const DividendProblem& problem = solved.problem;
    const auto [date, amount] = problem.dividends[0];
    const double boundary = std::exp(solved.log_boundary(0.0));
    const double level = std::log(boundary + amount);
    const double deviation = problem.volatility * std::sqrt(date);
    const double spot = std::exp(level - (problem.rate - problem.yield) * date -
                                 (place - 0.5 * deviation) * deviation);
    if (spot < 0.5 || spot > 2.0) {
        return std::nullopt;
    }
    const double slope = (4.0 * solved.log_boundary(0.01) - 3.0 * solved.log_boundary(0.0) -
                          solved.log_boundary(0.02)) /
                         (0.02 * solved.left);
    const auto put = with_exact_boundary(problem, solved.solution, spot);
    const auto volatility = static_cast<float>(problem.volatility);
    const auto closed = dp::fast::waiting_extra<false>(
        {date, 1.0 / spot, amount / spot, static_cast<float>(boundary),
         static_cast<float>(level - std::log(spot)), static_cast<float>(slope)},
        put.dates(), volatility);
    const auto own = dp::fast::waiting_extra<false>(put.first_ex_date(), put.dates(), volatility);
    if (!closed || !own) {
        return std::nullopt;
    }
    const double plan =
        (1.0 + amount) * std::exp(-problem.rate * date) - spot * std::exp(-problem.yield * date);
    return Extra{spot, solved.solution.at(spot).price - plan, spot * closed->value, closed->doubt,
                 spot * own->value};
}

// The extra values are far above the solver's own errors, but so small that the pricer has to stay
// close to the closed form.
void the_closed_form_matches_the_solver() {
    std::vector<double> with_one;
    std::vector<double> with_more;
    for (const Solved& one : solved()) {
        for (const double place : {0.0, 1.0, 2.0, 3.0}) {
            const auto extra = one.waits() ? extra_at(one, place) : std::nullopt;
            if (extra && extra->exact > 1e-6 && extra->exact < 1e-4) {
                expect_near(extra->closed / extra->exact, 1.0, extra->doubt, one.name);
                const double own = extra->own / extra->exact;
                expect_near(own, 1.0, extra->doubt, one.name + ", with the pricer's numbers");
                auto& errors = one.problem.dividends.size() == 1U ? with_one : with_more;
                errors.push_back(std::abs(own - 1.0));
            }
        }
    }
    for (auto* const errors : {&with_one, &with_more}) {
        expect_true(errors->size() > 40U, "enough puts");
        std::ranges::sort(*errors);
        expect_near((*errors)[errors->size() / 2U], 0.0, 0.03, "half of the errors");
        expect_near((*errors)[errors->size() * 9U / 10U], 0.0, 0.1, "nine of ten errors");
    }
}

// With the exact boundary, the pricer needs no correction. The closed form is too low if the next
// dividend soon ends the time in which exercise pays, but then the pricer should not follow it.
// Outside the promised range, where that dividend is worth almost as much as the interest until
// then, a price can get worse by more than 1e-4.
void an_exact_price_hardly_changes() {
    // The worst corner of the promised range: two yearly dividends, as large as it allows.
    const DividendProblem corner{0.005, 0.0025, 0.05, 2.0007, {{1.0, 0.00175}, {2.0, 0.00175}}};
    std::vector<Solved> all = solved();
    all.push_back({"corner", corner, DividendPut(corner, dp::fast::dividend_put_labels), 1.0});
    int corrected = 0;
    for (const Solved& one : all) {
        for (double spot = 0.5; spot < 1.3; spot += 0.02) {
            if (one.solution.exercised(spot)) {
                continue;
            }
            auto put = with_exact_boundary(one.problem, one.solution, spot);
            const ExactBoundary level{one.solution, -std::log(spot)};
            const double with = put.held(level).value;
            put.leave_out_closed_form();
            const double without = put.held(level).value;
            corrected += with != without ? 1 : 0;
            const double exact = one.solution.at(spot).price / spot;
            const double worse = std::abs(with - exact) - std::abs(without - exact);
            expect_true(worse < 1e-5, one.name + ", spot " + std::to_string(spot) + ", worse by " +
                                          std::to_string(1e6 * worse) + " millionths");
        }
    }
    expect_true(corrected > 1'000, "enough puts");
}

// If it is almost certain that someone exercises right after the ex-date, the price does not depend
// on the boundary. Without the closed form, a boundary that is off by 0.1% would change some of
// these prices by more than 1e-4.
void a_wrong_boundary_hardly_matters() {
    int puts = 0;
    for (const Solved& one : solved()) {
        for (const double place : {5.0, 8.0}) {
            const auto extra = one.waits() ? extra_at(one, place) : std::nullopt;
            if (!extra) {
                continue;
            }
            ++puts;
            const double exact = one.solution.at(extra->spot).price;
            for (const double move : {-0.001, 0.0, 0.001}) {
                const double found =
                    price_with_exact_boundary(one.problem, one.solution, extra->spot, move);
                expect_near(found / extra->spot, exact / extra->spot, 5e-8,
                            one.name + ", boundary moved by " + std::to_string(move));
            }
        }
    }
    expect_true(puts > 200, "enough puts");
}

}  // namespace

int main() {
    return run_tests({
        {"the_mean_square_matches_its_definition", the_mean_square_matches_its_definition},
        {"the_closed_form_matches_the_solver", the_closed_form_matches_the_solver},
        {"an_exact_price_hardly_changes", an_exact_price_hardly_changes},
        {"a_wrong_boundary_hardly_matters", a_wrong_boundary_hardly_matters},
    });
}
