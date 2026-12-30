// The formula for puts on stocks with cash dividends: against direct integration, against the
// solver, and against itself with inputs that are a little different.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../apps/exact_boundary.hpp"
#include "check.hpp"
#include "dividend_problems.hpp"
#include "dividend_weights.hpp"

namespace {

using dp::CashDividend;
using dp::fast::AllGreeks;
using dp::fast::DividendProblem;
using dp::fast::DividendPut;
using dp::fast::ExpiryTerms;
using dp::fast::SinglePut;

using Weights = dp::fast::DividendWeights<32>;

// --- European puts -------------------------------------------------------------------------------

[[nodiscard]] double normal_cdf(const double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
[[nodiscard]] double normal_pdf(const double x) {
    return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::acos(-1.0));
}

// A European put on a stock that is worth `stock` right after the dividend before `next`. A stock
// that is worth less than a dividend falls to zero, or below zero.
[[nodiscard]] double european(const DividendProblem& problem, const std::size_t next,
                              const double stock, const bool below_zero) {
    const bool last = next == problem.dividends.size();
    const double time = (last ? problem.maturity : problem.dividends[next].ex_time) -
                        (next > 0U ? problem.dividends[next - 1U].ex_time : 0.0);
    const double discount = std::exp(-problem.rate * time);
    const double forward = stock * std::exp((problem.rate - problem.yield) * time);
    const double deviation = problem.volatility * std::sqrt(time);
    if (last) {
        if (forward <= 0.0) {
            return discount * (1.0 - forward);
        }
        const double d = std::log(forward) / deviation + 0.5 * deviation;
        return discount * (normal_cdf(deviation - d) - forward * normal_cdf(-d));
    }
    static const dp::fast::GaussLegendre rule = dp::fast::gauss_legendre(80);
    constexpr double widest = 8.0;  // standard deviations
    double value = 0.0;
    for (std::size_t k = 0; k < rule.nodes.size(); ++k) {
        const double z = widest * rule.nodes[k];
        const double after =
            forward * std::exp(deviation * (z - 0.5 * deviation)) - problem.dividends[next].amount;
        value +=
            widest * rule.weights[k] * normal_pdf(z) *
            european(problem, next + 1U, below_zero ? after : std::max(after, 0.0), below_zero);
    }
    return discount * value;
}

// The formulas let a stock fall below zero, and a second one takes back what the put gets too much
// for that.
void european_puts_match_direct_integration() {
    for (const auto& [volatility, borrow, spot, size] :
         {std::array{0.2, 0.0, 1.0, 1.0}, std::array{0.2, 0.02, 0.8, 1.0},
          std::array{0.6, 0.01, 1.3, 1.0}, std::array{0.1, 0.02, 1.1, 2.0},
          std::array{1.0, 0.0, 0.7, 1.0}, std::array{1.0, 0.02, 0.6, 1.5}}) {
        DividendProblem problem{0.05, borrow, volatility, 0.9, {}};
        for (const auto& [date, amount] :
             {CashDividend{0.2, 0.012}, CashDividend{0.45, 0.02}, CashDividend{0.75, 0.01}}) {
            problem.dividends.push_back({date, size * amount});
            const ExpiryTerms terms = terms_of(problem);
            const SinglePut<false> put(terms, spot, 1.0, volatility);
            const std::string name = std::to_string(problem.dividends.size()) +
                                     " dividends, volatility " + std::to_string(volatility);
            const double with = european(problem, 0, spot, true) / spot;
            expect_near(put.european().value, with, 5e-7, name);
            const double without = european(problem, 0, spot, false) / spot;
            expect_near(dp::fast::below_zero<false>(terms, put.option().volatility, 1.0 / spot),
                        with - without, 1e-6, name + ", what is below zero");
        }
    }
}

// The same with as many dividends as the pricer allows, step by step from expiry back to today.
// Each step adds up the values at evenly spaced prices of the stock, which is very accurate for
// smooth functions. A stock that falls below a dividend does not matter here.
[[nodiscard]] double european_step_by_step(const DividendProblem& problem, const double spot) {
    const double spacing = 0.2 * problem.volatility * std::sqrt(first_date(problem));
    const int each_side =
        static_cast<int>(9.0 * problem.volatility * std::sqrt(problem.maturity) / spacing) + 1;
    std::vector<double> values;  // right before the ex-date that was handled last
    // What the put is worth at `stock`, right after the dividend before `next`.
    const auto after = [&](const std::size_t next, const double stock) {
        const bool last = next == problem.dividends.size();
        const double from = next > 0U ? problem.dividends[next - 1U].ex_time : 0.0;
        const double time = (last ? problem.maturity : problem.dividends[next].ex_time) - from;
        const double drift = (problem.rate - problem.yield) * time;
        const double deviation = problem.volatility * std::sqrt(time);
        if (stock <= 0.0) {
            return 1.0;
        }
        if (last) {
            return european(problem, next, stock, true);
        }
        double sum = 0.0;
        for (int k = -each_side; k <= each_side; ++k) {
            const double z = (spacing * k - std::log(stock) - drift) / deviation + 0.5 * deviation;
            sum += values[static_cast<std::size_t>(k + each_side)] * normal_pdf(z);
        }
        return std::exp(-problem.rate * time) * sum * spacing / deviation;
    };
    for (std::size_t next = problem.dividends.size(); next > 0U; --next) {
        std::vector<double> before;
        for (int k = -each_side; k <= each_side; ++k) {
            before.push_back(
                after(next, std::exp(spacing * k) - problem.dividends[next - 1U].amount));
        }
        values = before;
    }
    return after(0, spot);
}
void european_puts_with_many_dividends() {
    for (const double volatility : {0.1, 0.35}) {
        DividendProblem problem{0.06, 0.02, volatility, 3.0, {}};
        for (std::size_t j = 0; j < dp::fast::most_dividends; ++j) {
            const auto place = static_cast<double>(j);
            problem.dividends.push_back({0.2 * place + 0.15, 0.003 + 0.002 * std::sin(place)});
        }
        const ExpiryTerms terms = terms_of(problem);
        for (const double spot : {0.8, 1.0, 1.25}) {
            const SinglePut<false> put(terms, spot, 1.0, volatility);
            expect_near(
                put.european().value, european_step_by_step(problem, spot) / spot, 5e-7,
                "volatility " + std::to_string(volatility) + ", spot " + std::to_string(spot));
        }
    }
}

// --- With the exact boundary ---------------------------------------------------------------------

class Errors {
   public:
    void add(const double error) { sizes_.push_back(std::abs(error)); }

    [[nodiscard]] std::size_t count() const { return sizes_.size(); }
    [[nodiscard]] double rmse() const {
        double squares = 0.0;
        for (const double size : sizes_) {
            squares += size * size;
        }
        return std::sqrt(squares / static_cast<double>(count()));
    }
    // The size that this share of all errors does not exceed.
    [[nodiscard]] double most_of(const double share) const {
        std::vector<double> sorted = sizes_;
        std::sort(sorted.begin(), sorted.end());
        const auto place = static_cast<std::size_t>(share * static_cast<double>(count()));
        return sorted.at(std::min(place, count() - 1U));
    }
    [[nodiscard]] double largest() const { return most_of(1.0); }

   private:
    std::vector<double> sizes_;
};

// Gate 2 of task 10C in small: with the exact boundary, the formula returns the solver's prices.
void prices_match_the_solver() {
    const DividendRequest request = random_problems(4);
    Errors all;
    Errors near_boundary;
    for (std::uint64_t row = 0; row < 240; ++row) {
        const DividendSample sample = sample_row(request, row);
        const DividendProblem& problem = sample.problem;
        const DividendPut solution(problem, dp::fast::dividend_put_labels);
        const auto add = [&](Errors& errors, const double spot) {
            if (!solution.exercised(spot)) {
                errors.add(
                    (price_with_exact_boundary(problem, solution, spot) - solution.at(spot).price) /
                    spot);
            }
        };
        for (const double spot : sample.spots) {
            add(all, spot);
        }
        const std::optional<double> near = spot_near_boundary(
            request.range, problem, solution.log_boundary(0, first_date(problem)),
            RowRandom(request.seed, near_boundary_partition, row));
        if (near) {
            add(near_boundary, *near);
        }
    }
    expect_true(all.count() > 400U && near_boundary.count() > 70U, "enough prices");
    expect_near(all.rmse(), 0.0, 1e-6, "RMSE");
    expect_near(all.largest(), 0.0, 1e-5, "largest error");
    expect_near(near_boundary.rmse(), 0.0, 2e-6, "RMSE near the boundary");
    expect_near(near_boundary.largest(), 0.0, 1e-5, "largest error near the boundary");
}

// Contracts for which the formula once was off by much more than for random ones.
void prices_of_hard_contracts() {
    const auto compare = [](const DividendProblem& problem, const double spot,
                            const std::string& name) {
        const DividendPut solution(problem, dp::fast::dividend_put_labels);
        expect_near(price_with_exact_boundary(problem, solution, spot) / spot,
                    solution.at(spot).price / spot, 1e-5, name);
    };
    // Far below the boundary right before the ex-date, a small borrow cost decides whether exercise
    // still pays. Very volatile stocks get there.
    for (const double share : {0.0, 1e-12, 1e-6, 1e-4, 1e-2, 0.03, 0.1, 0.2, 0.3, 0.5}) {
        const std::string name = "borrow cost of " + std::to_string(share) + " times the rate";
        for (const double spot : {0.712, 0.9, 1.2}) {
            compare({0.08, 0.08 * share, 1.0, 1.0007, {{1.0, 0.03}}}, spot, name);
            compare({0.08, 0.08 * share, 1.0, 1.1, {{0.95, 0.03}}}, spot, name);
        }
        compare({0.005,
                 0.005 * share,
                 0.707,
                 2.0007,
                 {{0.0007, 0.0035}, {1.0007, 0.0035}, {2.0, 0.0035}}},
                0.504, name);
    }
    // Two dividends within a day.
    for (const double between : {1e-9, 1e-4, 1.0 / 365.0}) {
        for (const double spot : {0.6, 0.9, 1.2}) {
            compare({0.005, 0.001, 0.9, 1.05, {{0.9, 0.01}, {0.9 + between, 0.01}}}, spot,
                    std::to_string(365.0 * between) + " days between two dividends");
        }
    }
}

// --- With made-up weights ------------------------------------------------------------------------

template <bool greeks>
[[nodiscard]] SinglePut<greeks> priced(const Weights& weights, const DividendProblem& problem,
                                       const double spot) {
    SinglePut<greeks> put(terms_of(problem), spot, 1.0, problem.volatility);
    put.start();
    put.finish(corrections(weights, put));
    return put;
}
[[nodiscard]] double price(const Weights& weights, const DividendProblem& problem,
                           const double spot) {
    return priced<false>(weights, problem, spot).quote();
}

// Even weights that make no sense give prices, and all Greeks belong to the same price.
void any_weights_give_a_price() {
    const DividendRequest request = random_problems(4);
    for (const double size : {0.0, 0.03, 0.3, 3.0}) {
        const Weights weights(random_weights<32>(size, 2));
        Errors differences;
        for (std::uint64_t row = 0; row < 1500; ++row) {
            const auto [problem, spots, stratum] = sample_row(request, row);
            for (const double spot : spots) {
                const std::string name =
                    "row " + std::to_string(row) + ", weights of size " + std::to_string(size);
                const AllGreeks all = priced<true>(weights, problem, spot).quote();
                for (const double number :
                     {all.price, all.delta, all.gamma, all.vega, all.theta, all.rho}) {
                    expect_true(std::isfinite(number), name);
                }
                const double alone = price(weights, problem, spot);
                expect_true(alone > 1.0 - spot - 1e-14, name + ": exercising pays more");
                differences.add((alone - all.price) / spot);
            }
        }
        expect_near(differences.largest(), 0.0, 5e-7, "the price alone and with all Greeks");
    }
}

// The same for two dividends with almost the same ex-date.
void close_dates_give_a_price() {
    const DividendRequest request = random_problems(4);
    const Weights weights(random_weights<32>(0.02, 3));
    int tested = 0;
    for (const double between : {1e-12, 1e-9, 1e-7, 1e-5, 1e-3}) {
        for (std::uint64_t row = 0; row < 1500; ++row) {
            auto [problem, spots, stratum] = sample_row(request, row);
            const std::size_t count = problem.dividends.size();
            if (count == 0U || count == dp::fast::most_dividends) {
                continue;
            }
            // Splits one dividend into two halves.
            const std::size_t split = row % count;
            CashDividend half = problem.dividends[split];
            half.amount *= 0.5;
            problem.dividends[split] = half;
            half.ex_time += between;
            const auto place = static_cast<std::ptrdiff_t>(split + 1U);
            problem.dividends.insert(problem.dividends.begin() + place, half);
            if (half.ex_time >=
                (split + 1U < count ? problem.dividends[split + 2U].ex_time : problem.maturity)) {
                continue;
            }
            ++tested;
            const AllGreeks all = priced<true>(weights, problem, spots[0]).quote();
            for (const double number :
                 {all.price, all.delta, all.gamma, all.vega, all.theta, all.rho}) {
                expect_true(std::isfinite(number), "row " + std::to_string(row) + ", " +
                                                       std::to_string(between) + " years between");
            }
        }
    }
    expect_true(tested > 5000, "enough pairs of dividends");
}

// Without a borrow cost, the pricer has formulas of its own. The price does not depend on them.
void a_tiny_borrow_cost_changes_nothing() {
    const DividendRequest request = random_problems(4);
    for (const double size : {0.0, 0.02}) {
        const Weights weights(random_weights<32>(size, 3));
        Errors differences;
        for (std::uint64_t row = 0; row < 3000; ++row) {
            auto [problem, spots, stratum] = sample_row(request, row);
            const auto held = [&](const double cost) {
                problem.yield = cost * problem.rate;
                const SinglePut<false> put = priced<false>(weights, problem, spots[0]);
                return put.exercised() ? 1.0 / spots[0] - 1.0 : put.held().value;
            };
            const double without = held(0.0);
            differences.add(held(1e-12) - without);
            differences.add(held(1e-6) - without);
        }
        expect_near(differences.rmse(), 0.0, 5e-7, "a tiny borrow cost, RMSE");
        expect_near(differences.largest(), 0.0, 1e-5, "a tiny borrow cost, largest difference");
    }
}

void impossible_contracts_are_refused() {
    const auto price_of = [](const DividendProblem& problem, const double spot,
                             const double strike) {
        static_cast<void>(SinglePut<false>(terms_of(problem), spot, strike, problem.volatility));
    };
    const auto refused = [&](const DividendProblem& problem, const double spot, const double strike,
                             const std::string& name) {
        expect_throws<std::invalid_argument>([&] { price_of(problem, spot, strike); }, name);
    };
    const auto with_dividends = [](const std::size_t count) {
        DividendProblem problem{0.05, 0.01, 0.3, 3.0, {}};
        for (std::size_t j = 1; j <= count; ++j) {
            problem.dividends.push_back({0.1 * static_cast<double>(j), 0.002});
        }
        return problem;
    };
    price_of(with_dividends(14), 1.0, 1.0);
    for (const std::size_t count : {15U, 16U, 17U, 40U}) {
        refused(with_dividends(count), 1.0, 1.0, std::to_string(count) + " dividends");
    }
    const DividendProblem good = with_dividends(2);
    const double nothing = std::nan("");
    for (const double bad : {0.0, -1.0, nothing}) {
        const std::string name = std::to_string(bad);
        refused(good, bad, 1.0, "spot " + name);
        refused(good, 1.0, bad, "strike " + name);
        refused({0.05, 0.01, bad, 3.0, good.dividends}, 1.0, 1.0, "volatility " + name);
        refused({bad, 0.0, 0.3, 3.0, good.dividends}, 1.0, 1.0, "rate " + name);
        refused({0.05, 0.01, 0.3, bad, {}}, 1.0, 1.0, "maturity " + name);
        refused({0.05, 0.01, 0.3, 3.0, {{0.1, bad}}}, 1.0, 1.0, "dividend " + name);
        refused({0.05, 0.01, 0.3, 3.0, {{bad, 0.002}}}, 1.0, 1.0, "ex-date " + name);
    }
    refused({0.05, 0.05, 0.3, 3.0, {}}, 1.0, 1.0, "a borrow cost as high as the rate");
    refused({0.05, -0.01, 0.3, 3.0, {}}, 1.0, 1.0, "a negative borrow cost");
    refused({0.05, 0.01, 0.3, 3.0, {{3.0, 0.002}}}, 1.0, 1.0, "a dividend at expiry");
    refused({0.05, 0.01, 0.3, 3.0, {{0.2, 0.002}, {0.1, 0.002}}}, 1.0, 1.0, "dates out of order");
}

// Along a line, a jump changes some fourth difference by three times its size. A smooth function
// hardly has any.
template <class Function>
[[nodiscard]] double largest_jump(const Function& at) {
    constexpr int steps = 41;
    std::array<double, steps> values;
    for (int step = 0; step < steps; ++step) {
        values[static_cast<std::size_t>(step)] = at(step - steps / 2);
    }
    double largest = 0.0;
    for (std::size_t k = 4; k < values.size(); ++k) {
        const double fourth = values[k] - 4.0 * values[k - 1U] + 6.0 * values[k - 2U] -
                              4.0 * values[k - 3U] + values[k - 4U];
        largest = std::max(largest, std::abs(fourth) / 3.0);
    }
    return largest;
}
// Exercise starts to pay before an ex-date when the interest gets larger than the dividend. The
// price itself has a kink there.
[[nodiscard]] bool has_kink_nearby(const DividendProblem& problem) {
    double from = 0.0;
    for (const CashDividend& dividend : problem.dividends) {
        const double interest = problem.rate * (dividend.ex_time - from);
        if (std::abs(dividend.amount / interest - 1.0) < 0.1) {
            return true;
        }
        from = dividend.ex_time;
    }
    return false;
}

// The pricer chooses its points and its formulas for each option. No choice may show.
void prices_have_no_jumps() {
    const DividendRequest request = random_problems(4);
    const Weights weights(random_weights<32>(0.02, 3));
    int kinks = 0;
    for (std::uint64_t row = 0; row < 600; ++row) {
        const DividendSample sample = sample_row(request, row);
        const DividendProblem& problem = sample.problem;
        const double deviation = problem.volatility * std::sqrt(problem.maturity);
        // The steps are small for the stock's moves until the first ex-date, too. Within such a
        // move, the price may pass from the closed form for waiting to what the made-up weights
        // say. They are much further off than a trained network.
        const double soon = problem.volatility * std::sqrt(first_date(problem));
        // Not close to the boundary, where made-up weights leave a kink.
        double spot = sample.spots[0];
        const SinglePut<false> put = priced<false>(weights, problem, spot);
        if (put.exercise_pays()) {
            const auto boundary = static_cast<double>(put.boundary_today());
            spot *= std::exp(std::max(0.0, boundary + 0.1 * deviation));
        }
        const auto held = [&](const DividendProblem& moved, const double at) {
            return priced<false>(weights, moved, at).held().value * at / spot;
        };
        const std::string name = "row " + std::to_string(row) + ", jump along the ";
        expect_near(largest_jump([&](const int step) {
                        DividendProblem moved = problem;
                        moved.volatility *= 1.0 + 0.002 * step;
                        return held(moved, spot);
                    }),
                    0.0, 1e-6, name + "volatility");
        expect_near(largest_jump([&](const int step) {
                        return held(problem, spot * std::exp(0.004 * step * soon));
                    }),
                    0.0, 1e-6, name + "spot");
        if (has_kink_nearby(problem)) {
            ++kinks;
            continue;
        }
        // Periods with much interest get more points, so the rate has a switch of its own.
        expect_near(largest_jump([&](const int step) {
                        DividendProblem moved = problem;
                        moved.rate *= 1.0 + 0.001 * step;
                        return held(moved, spot);
                    }),
                    0.0, 3e-6, name + "rate");
    }
    expect_true(kinks < 60, "few problems are left out");
}

// While the spot or the volatility changes, a jump is only possible where the pricer starts to
// decide something else. This finds all these places along long lines.
void prices_do_not_jump_where_the_pricer_switches() {
    const DividendRequest request = random_problems(4);
    const Weights weights(random_weights<32>(0.02, 3));
    Errors jumps;
    for (std::uint64_t row = 0; row < 6000; ++row) {
        const DividendSample sample = sample_row(request, row);
        const DividendProblem& problem = sample.problem;
        const auto search = [&](const Range& line, const auto& put_at) {
            constexpr int steps = 50;
            double from = line.low;
            auto choices = put_at(from).choices();
            for (int step = 1; step <= steps; ++step) {
                const double to = line.low + (line.high - line.low) * step / steps;
                const auto new_choices = put_at(to).choices();
                if (new_choices != choices && !new_choices.exercised && !choices.exercised) {
                    double before = from;
                    double behind = to;
                    while (behind - before > 1e-9) {
                        const double middle = 0.5 * (before + behind);
                        (put_at(middle).choices() == choices ? before : behind) = middle;
                    }
                    jumps.add(put_at(behind).held().value - put_at(before).held().value);
                }
                from = to;
                choices = new_choices;
            }
        };
        search(allowed_spots(request.range, problem), [&](const double log_spot) {
            return priced<false>(weights, problem, std::exp(log_spot));
        });
        const double highest = std::min(1.0, 1.0 / std::sqrt(problem.maturity));
        DividendProblem moved = problem;
        search(
            {std::max(0.05, 0.6 * problem.volatility), std::min(highest, 1.4 * problem.volatility)},
            [&](const double volatility) {
                moved.volatility = volatility;
                return priced<false>(weights, moved, sample.spots[0]);
            });
    }
    expect_true(jumps.count() > 9000U, "enough switches");
    // Where an integral gets more points, the price jumps by the error that the fewer ones had.
    expect_near(jumps.rmse(), 0.0, 4e-8, "jumps, RMSE");
    expect_near(jumps.largest(), 0.0, 1e-6, "largest jump");  // what gate 6 allows
}

// At today's boundary, a put is worth what exercise pays, whatever the weights are. From some
// distance on, its price is the plain formula.
void the_known_error_fades() {
    const DividendRequest request = random_problems(4);
    const Weights weights(random_weights<32>(0.02, 3));
    int tested = 0;
    for (std::uint64_t row = 0; row < 600; ++row) {
        const auto [problem, spots, stratum] = sample_row(request, row);
        const SinglePut<false> put = priced<false>(weights, problem, spots[0]);
        if (!put.exercise_pays()) {
            continue;
        }
        ++tested;
        const std::string name = "row " + std::to_string(row);
        const double boundary = spots[0] * std::exp(static_cast<double>(put.boundary_today()));
        const double above = boundary * (1.0 + 1e-6);
        expect_near(price(weights, problem, above) / above, (1.0 - above) / above, 1e-6,
                    name + ", at the boundary");
        const double reach = 0.25 * problem.volatility * std::sqrt(problem.maturity);
        const double end = boundary * std::exp(0.999 * reach);
        const SinglePut<false> there = priced<false>(weights, problem, end);
        const double formula = std::max(there.held().value, (1.0 - end) / end);
        expect_near(there.quote() / end, formula, 1e-7, name + ", at the end");
    }
    expect_true(tested > 250, "enough puts that may be exercised");
}

// A derivative from shifted inputs, and how much it still changes with the size of the shift.
struct Estimate {
    double value;
    double doubt;
};
// Of several sizes, takes the one that matters least.
template <class Function>
[[nodiscard]] Estimate best(double shift, const Function& estimate) {
    double last = estimate(shift);
    Estimate result{last, 1e30};
    for (int half = 0; half < 7; ++half) {
        shift *= 0.5;
        const double now = estimate(shift);
        if (std::abs(now - last) < result.doubt) {
            result = {now, std::abs(now - last)};
        }
        last = now;
    }
    return result;
}
template <class Function>
[[nodiscard]] Estimate slope(const double shift, const Function& f) {
    return best(shift, [&](const double h) {
        return (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h);
    });
}

void move_date(DividendProblem& problem, const double years) {
    problem.maturity -= years;
    for (CashDividend& dividend : problem.dividends) {
        dividend.ex_time -= years;
    }
}

// How the Greeks are judged: in units of the spot, gamma for a change of 1%, theta for a day, and
// rho for a percentage point.
constexpr std::array<const char*, 5> greek_names{"delta", "gamma", "vega", "theta", "rho"};
[[nodiscard]] std::array<double, 5> in_units(const AllGreeks& all, const double spot) {
    return {all.delta, 0.01 * spot * all.gamma, all.vega / spot, all.theta / (365.0 * spot),
            0.01 * all.rho / spot};
}

// The Greeks away from today's boundary. Near it, a shift may cross it.
void greeks_match_shifted_inputs() {
    const DividendRequest request = random_problems(1'000'000);  // no corners
    const Weights weights(random_weights<32>(0.02, 1));
    // About a tenth of what the pricer itself may be off.
    constexpr std::array<double, 5> allowed{1e-5, 3e-5, 2e-5, 1e-7, 1e-6};
    int puts = 0;
    std::array<Errors, 5> errors;
    for (std::uint64_t row = 1; row <= 3000; ++row) {
        const auto [problem, spots, stratum] = sample_row(request, row);
        const double spot = spots[0];
        const double deviation = problem.volatility * std::sqrt(problem.maturity);
        const double move = std::min(0.02, 0.1 * deviation);
        const SinglePut<true> put = priced<true>(weights, problem, spot);
        if (has_kink_nearby(problem) ||
            (put.exercise_pays() &&
             static_cast<double>(put.boundary_today().value) > -(0.25 * deviation + 2.2 * move))) {
            continue;
        }
        const AllGreeks all = put.quote();
        if (all.gamma == 0.0) {
            continue;  // Exercise pays more than what the formula finds for waiting.
        }
        ++puts;
        // Without the choice to exercise today, because made-up weights can make it pay anywhere.
        const auto value = [&](const DividendProblem& p, const double at) {
            return priced<false>(weights, p, at).held().value * at / spot;
        };
        const auto by_spot = [&](const double h) { return value(problem, spot * std::exp(h)); };
        const auto by = [&](const double shift, const auto& change) {
            return slope(shift, [&](const double h) {
                DividendProblem shifted = problem;
                change(shifted, h);
                return value(shifted, spot);
            });
        };
        const Estimate delta = slope(move, by_spot);
        // From the change of delta, because the prices are rounded.
        const Estimate gamma = slope(move, [&](const double h) {
            return priced<true>(weights, problem, spot * std::exp(h)).quote().delta;
        });
        const std::array<Estimate, 5> shifted{
            delta, gamma,
            by(0.04 * problem.volatility,
               [](DividendProblem& p, const double h) { p.volatility += h; }),
            by(0.1 * first_date(problem), move_date),
            by(0.04 * problem.rate, [](DividendProblem& p, const double h) { p.rate += h; })};
        const std::array<double, 5> exact = in_units(all, spot);
        constexpr std::array<double, 5> units{1.0, 0.01, 1.0, 1.0 / 365.0, 0.01};
        for (std::size_t k = 0; k < units.size(); ++k) {
            if (units[k] * shifted[k].doubt < allowed[k]) {
                errors[k].add(exact[k] - units[k] * shifted[k].value);
            }
        }
    }
    for (std::size_t k = 0; k < greek_names.size(); ++k) {
        // The rest are puts where the estimates depend on the shift, because one of them crosses a
        // kink.
        expect_true(errors[k].count() > static_cast<std::size_t>(0.98 * puts), greek_names[k]);
        expect_near(errors[k].most_of(0.99), 0.0, allowed[k], greek_names[k]);
        expect_near(errors[k].rmse(), 0.0, allowed[k], greek_names[k]);
        // In a few cases, the slope of the price is off, and not the Greek. The points of the
        // integrals move with the inputs, and so does the small error of the price.
        expect_near(errors[k].largest(), 0.0, 30.0 * allowed[k], greek_names[k]);
    }
}

// Far below the boundary, exercise is certain in a period until the boundary falls. With too few
// points for that, the price has ripples while the volatility changes, and vega is not its slope.
void prices_far_in_the_money_have_no_ripples() {
    struct Case {
        double spot;
        DividendProblem problem;
    };
    const auto every = [](const std::size_t count, const double first, const double interval,
                          const double amount) {
        std::vector<CashDividend> dividends(count);
        for (std::size_t k = 0; k < count; ++k) {
            dividends[k] = {first + static_cast<double>(k) * interval, amount};
        }
        return dividends;
    };
    const std::array<Case, 4> cases{{
        {0.7992,
         {0.0798, 0.00325, 0.0861, 0.6068, {{0.0072, 0.00515}, {0.2527, 0.004}, {0.5022, 0.0052}}}},
        {0.5713, {0.0646, 0.0019, 0.0819, 2.8307, every(12, 0.033, 0.2493, 0.0031)}},
        {0.8198, {0.0545, 0.0024, 0.0782, 1.5102, every(6, 0.0385, 0.2543, 0.0037)}},
        {0.6629, {0.0596, 0.0274, 0.1404, 1.3779, {{0.0189, 0.0152}, {1.0519, 0.0149}}}},
    }};
    const Weights weights(random_weights<32>(0.02, 3));
    for (const Case& each : cases) {
        // What the price gains from step to step, less Simpson's rule for vega.
        const double step = 0.004 * each.problem.volatility;
        DividendProblem moved = each.problem;
        const auto at = [&](const int k) {
            moved.volatility = each.problem.volatility + k * step;
            return priced<true>(weights, moved, each.spot).quote();
        };
        double rest = 0.0;
        double lowest = 0.0;
        double highest = 0.0;
        AllGreeks before = at(-20);
        for (int k = -20; k < 20; k += 2) {
            const AllGreeks middle = at(k + 1);
            const AllGreeks behind = at(k + 2);
            rest += behind.price - before.price -
                    step / 3.0 * (before.vega + 4.0 * middle.vega + behind.vega);
            lowest = std::min(lowest, rest);
            highest = std::max(highest, rest);
            before = behind;
        }
        expect_near(highest - lowest, 0.0, 6e-7, "ripples at " + std::to_string(each.spot));
    }
}

// Close to today's boundary, the integrals are hard, because their functions are steep there. If
// the points were too few, delta would have ripples, and gamma would not be its slope any more.
void gamma_is_the_slope_of_delta_up_to_the_boundary() {
    const DividendRequest request = random_problems(1'000'000);  // no corners
    const Weights weights(random_weights<32>(0.02, 3));
    for (const bool with_dividends : {true, false}) {
        Errors errors;
        for (std::uint64_t row = 0; row < 1500; ++row) {
            auto [problem, spots, stratum] = sample_row(request, row);
            if (!with_dividends) {
                problem.dividends.clear();
            }
            const SinglePut<false> somewhere = priced<false>(weights, problem, spots[0]);
            if (!somewhere.exercise_pays()) {
                continue;
            }
            const double boundary =
                spots[0] * std::exp(static_cast<double>(somewhere.boundary_today()));
            const double deviation = problem.volatility * std::sqrt(first_date(problem));
            for (const double distance : {0.02, 0.04, 0.1}) {
                const double step = 0.1 * distance;
                std::array<AllGreeks, 5> around{};
                bool held = true;
                for (std::size_t k = 0; k < around.size(); ++k) {
                    const double place = distance + step * (static_cast<double>(k) - 2.0);
                    const double spot = boundary * std::exp(place * deviation);
                    around[k] = priced<true>(weights, problem, spot).quote();
                    held = held && around[k].gamma != 0.0;
                }
                if (!held) {
                    continue;  // Exercise pays more than what the formula finds for waiting.
                }
                const double expected = (8.0 * (around[3].delta - around[1].delta) -
                                         (around[4].delta - around[0].delta)) /
                                        (12.0 * step * deviation);
                const double spot = boundary * std::exp(distance * deviation);
                errors.add(0.01 * (spot * around[2].gamma - expected));
            }
        }
        const std::string name = with_dividends ? "gamma" : "gamma without dividends";
        expect_true(errors.count() > 1200U, name + ": enough puts");
        expect_near(errors.most_of(0.9), 0.0, 1.5e-4, name);
        expect_near(errors.most_of(0.99), 0.0, 1e-3, name + ", nearly all puts");
    }
}

// Training moves the boundary past some spots. A price and delta that jump there would mislead it.
void a_waiting_put_does_not_notice_the_boundary() {
    const DividendRequest request = random_problems(4);
    const Weights weights(random_weights<32>(0.02, 3));
    int tested = 0;
    for (std::uint64_t row = 0; row < 1500; ++row) {
        const auto [problem, spots, stratum] = sample_row(request, row);
        const SinglePut<false> somewhere = priced<false>(weights, problem, spots[0]);
        if (!somewhere.exercise_pays()) {
            continue;
        }
        const double boundary =
            spots[0] * std::exp(static_cast<double>(somewhere.boundary_today()));
        if (boundary < 0.3) {
            continue;  // No spot is that low, and rounding errors are large there.
        }
        ++tested;
        const std::string name = "row " + std::to_string(row);
        const double low = boundary * (1.0 - 1e-5);
        const double high = boundary * (1.0 + 1e-5);
        const SinglePut<true> below = priced<true>(weights, problem, low);
        const SinglePut<true> above = priced<true>(weights, problem, high);
        expect_true(below.exercised() && !above.exercised(), name);
        expect_near(below.quote().price, 1.0 - low, 1e-14, name + ": it pays to exercise");
        const AllGreeks first = below.quote_of_waiting();
        const AllGreeks second = above.quote_of_waiting();
        // At the boundary, a put is worth what exercise pays.
        const double there = first.price + first.delta * (boundary - low);
        expect_near(there / boundary, (1.0 - boundary) / boundary, 1e-6,
                    name + ", at the boundary");
        expect_near((first.price + first.delta * (high - low)) / high, second.price / high, 5e-7,
                    name + ", price");
        const double gamma = std::max(std::abs(first.gamma), std::abs(second.gamma));
        expect_near(first.delta, second.delta, 1e-4 + gamma * (high - low), name + ", delta");
    }
    expect_true(tested > 500, "enough puts that may be exercised");
}

// Shortly before exercise stops paying, the stock can hardly move any more in that time. Then the
// boundary matters even where the start curve alone is far below the stock, because the network can
// lift it from there. If the points of the integral ended too early, theta would not add up to the
// change of the price.
void theta_adds_up_when_exercise_pays_for_hours() {
    const DividendRequest request = random_problems(1'000'000);  // no corners
    const Weights weights(random_weights<32>(0.5, 5));
    Errors errors;
    for (std::uint64_t row = 0; row < 3000; ++row) {
        auto [problem, spots, stratum] = sample_row(request, row);
        if (problem.dividends.empty()) {
            continue;
        }
        // Without a borrow cost, exercise stops paying when the interest until the ex-date is worth
        // less than the dividend. With one, it stops a little earlier.
        const double wait = std::log1p(problem.dividends[0].amount) / problem.rate;
        const double pays = 0.01 * wait;
        if (problem.dividends[0].ex_time < wait + pays) {
            continue;
        }
        move_date(problem, problem.dividends[0].ex_time - wait - pays);
        const SinglePut<false> somewhere = priced<false>(weights, problem, spots[0]);
        const double deviation = problem.volatility * std::sqrt(problem.maturity);
        const double spot =
            spots[0] * std::exp(static_cast<double>(somewhere.boundary_today()) + 0.1 * deviation);
        if (!somewhere.exercise_pays() || spot < 0.4) {
            continue;
        }
        // Simpson's rule for theta over most of that time.
        constexpr int steps = 32;
        const double step = 0.8 * pays / steps;
        const auto after = [&](const int k) {
            DividendProblem moved = problem;
            move_date(moved, k * step);
            return quote_of<true>(terms_of(moved), spot, moved.volatility,
                                  priced<true>(weights, moved, spot).held());
        };
        double change = 0.0;
        for (int k = 0; k <= steps; ++k) {
            const double weight = k == 0 || k == steps ? 1.0 : k % 2 == 1 ? 4.0 : 2.0;
            change += weight * step / 3.0 * after(k).theta;
        }
        errors.add((after(steps).price - after(0).price - change) / spot);
    }
    expect_true(errors.count() > 250U, "enough puts");
    expect_near(errors.most_of(0.9), 0.0, 1e-6, "the change of the price less the sum of theta");
}

// Near today's boundary, a price is what `held` returns, less a share of what `held` gets wrong at
// the boundary. This is the same in double precision, for a put that is worth holding.
struct PlainPrice {
    PlainPrice(const Weights& weights, const DividendProblem& problem_, const double spot)
        : problem(problem_), put(priced<false>(weights, problem, spot)) {
        distance = -static_cast<double>(put.boundary_today());
        // A little above the boundary, because the put is exercised below it.
        const double boundary = spot * std::exp(1e-7 - distance);
        const double held_there = priced<false>(weights, problem, boundary).held().value;
        const double error = (boundary * held_there - (1.0 - boundary)) / spot;
        const double h = distance / (0.25 * problem.volatility * std::sqrt(problem.maturity));
        value = put.held().value - error * std::pow(1.0 - h, 3) * (1.0 + 3.0 * h + 6.0 * h * h);
    }

    DividendProblem problem;
    SinglePut<false> put;
    double distance;  // from the boundary, in ln(spot)
    double value;     // in units of the spot
};

void greeks_match_where_the_known_error_fades() {
    const DividendRequest request = random_problems(1'000'000);  // no corners
    // Rounding errors of the prices matter more here, because the shifts are smaller.
    constexpr std::array<double, 5> allowed{1e-4, 4e-4, 4e-4, 5e-7, 2e-5};
    for (const double size : {0.0, 0.02}) {
        const Weights weights(random_weights<32>(size, 3));
        std::array<Errors, 5> errors;
        std::array<Errors, 5> corrections_;
        for (std::uint64_t row = 0; row < 3000; ++row) {
            const auto [problem, spots, stratum] = sample_row(request, row);
            const double deviation = problem.volatility * std::sqrt(problem.maturity);
            const SinglePut<false> somewhere = priced<false>(weights, problem, spots[0]);
            if (!somewhere.exercise_pays() || deviation < 0.1 || has_kink_nearby(problem)) {
                continue;
            }
            const double reach = 0.25 * deviation;
            const double spot =
                spots[0] * std::exp(static_cast<double>(somewhere.boundary_today()) + 0.35 * reach);
            const SinglePut<true> put = priced<true>(weights, problem, spot);
            const AllGreeks all = put.quote();
            if (all.gamma == 0.0) {
                continue;  // Exercise pays more than what the formula finds for waiting.
            }
            const PlainPrice plain(weights, problem, spot);
            expect_near(all.price / spot, plain.value, 1e-6, "row " + std::to_string(row));

            const auto by = [&](const double shift, const auto& change) {
                return slope(shift, [&](const double h) {
                    DividendProblem moved = problem;
                    change(moved, h);
                    return PlainPrice(weights, moved, spot).value;
                });
            };
            const Estimate delta = slope(0.1 * reach, [&](const double h) {
                const double at = spot * std::exp(h);
                return PlainPrice(weights, problem, at).value * at / spot;
            });
            const Estimate gamma = slope(0.1 * reach, [&](const double h) {
                return priced<true>(weights, problem, spot * std::exp(h)).quote().delta;
            });
            const Estimate vega = by(0.01 * problem.volatility,
                                     [](DividendProblem& p, const double h) { p.volatility += h; });
            const Estimate theta = by(0.01 * first_date(problem), move_date);
            const Estimate rho =
                by(0.01 * problem.rate, [](DividendProblem& p, const double h) { p.rate += h; });
            const std::array<double, 5> uncorrected = in_units(
                quote_of<true>(terms_of(problem), spot, problem.volatility, put.held()), spot);
            const std::array<double, 5> expected{delta.value, 0.01 * gamma.value, vega.value,
                                                 theta.value / 365.0, 0.01 * rho.value};
            const std::array<double, 5> exact = in_units(all, spot);
            for (std::size_t k = 0; k < exact.size(); ++k) {
                errors[k].add(exact[k] - expected[k]);
                corrections_[k].add(exact[k] - uncorrected[k]);
            }
        }
        expect_true(errors[0].count() > 400U, "enough puts near the boundary");
        for (std::size_t k = 0; k < greek_names.size(); ++k) {
            const std::string name = greek_names[k];
            expect_near(errors[k].most_of(0.9), 0.0, allowed[k], name + " near the boundary");
            expect_true(corrections_[k].most_of(0.5) > 10.0 * allowed[k],
                        name + ": the correction matters");
        }
    }
}

}  // namespace

int main() {
    return run_tests({
        {"european_puts_match_direct_integration", european_puts_match_direct_integration},
        {"european_puts_with_many_dividends", european_puts_with_many_dividends},
        {"prices_match_the_solver", prices_match_the_solver},
        {"prices_of_hard_contracts", prices_of_hard_contracts},
        {"any_weights_give_a_price", any_weights_give_a_price},
        {"close_dates_give_a_price", close_dates_give_a_price},
        {"a_tiny_borrow_cost_changes_nothing", a_tiny_borrow_cost_changes_nothing},
        {"impossible_contracts_are_refused", impossible_contracts_are_refused},
        {"prices_have_no_jumps", prices_have_no_jumps},
        {"prices_do_not_jump_where_the_pricer_switches",
         prices_do_not_jump_where_the_pricer_switches},
        {"the_known_error_fades", the_known_error_fades},
        {"greeks_match_shifted_inputs", greeks_match_shifted_inputs},
        {"prices_far_in_the_money_have_no_ripples", prices_far_in_the_money_have_no_ripples},
        {"gamma_is_the_slope_of_delta_up_to_the_boundary",
         gamma_is_the_slope_of_delta_up_to_the_boundary},
        {"a_waiting_put_does_not_notice_the_boundary", a_waiting_put_does_not_notice_the_boundary},
        {"greeks_match_where_the_known_error_fades", greeks_match_where_the_known_error_fades},
        {"theta_adds_up_when_exercise_pays_for_hours", theta_adds_up_when_exercise_pays_for_hours},
    });
}
