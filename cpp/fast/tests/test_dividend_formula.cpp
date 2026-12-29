// The formula for puts on stocks with cash dividends: against direct integration, against the
// solver, and against itself with inputs that are a little different.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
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
        const double density = std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
        value +=
            widest * rule.weights[k] * density *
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
                        return held(problem, spot * std::exp(0.004 * step * deviation));
                    }),
                    0.0, 1e-6, name + "spot");
        if (has_kink_nearby(problem)) {
            ++kinks;
            continue;
        }
        expect_near(largest_jump([&](const int step) {
                        DividendProblem moved = problem;
                        moved.rate *= 1.0 + 0.001 * step;
                        return held(moved, spot);
                    }),
                    0.0, 1e-6, name + "rate");
    }
    expect_true(kinks < 60, "few problems are left out");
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

void greeks_match_shifted_inputs() {
    const DividendRequest request = random_problems(1'000'000);  // no corners
    const Weights weights(random_weights<32>(0.02, 1));
    constexpr std::array<const char*, 5> names{"delta", "gamma", "vega", "theta", "rho"};
    // About a tenth of what the pricer itself may be off. Theta assumes that the boundary stays
    // where it is from one day to the next. Made-up weights move it, so theta may be off by more.
    constexpr std::array<double, 5> allowed{1e-5, 3e-5, 2e-5, 1e-6, 1e-6};
    int puts = 0;
    std::array<Errors, 5> errors;
    for (std::uint64_t row = 1; row <= 3000; ++row) {
        const auto [problem, spots, stratum] = sample_row(request, row);
        const double spot = spots[0];
        const double deviation = problem.volatility * std::sqrt(problem.maturity);
        const double move = std::min(0.02, 0.1 * deviation);
        const SinglePut<true> put = priced<true>(weights, problem, spot);
        // Near today's boundary, a shift may cross it, and theta leaves a small part out.
        if (put.exercise_pays() &&
            static_cast<double>(put.boundary_today().value) > -(0.25 * deviation + 2.2 * move)) {
            continue;
        }
        ++puts;
        const auto by_spot = [&](const double h) {
            return price(weights, problem, spot * std::exp(h)) / spot;
        };
        const auto by = [&](const double shift, const auto& change) {
            return slope(shift, [&](const double h) {
                DividendProblem shifted = problem;
                change(shifted, h);
                return price(weights, shifted, spot) / spot;
            });
        };
        const Estimate delta = slope(move, by_spot);
        const double here = by_spot(0.0);
        const Estimate second = best(2.0 * move, [&](const double h) {
            return (16.0 * (by_spot(h) + by_spot(-h)) - (by_spot(2.0 * h) + by_spot(-2.0 * h)) -
                    30.0 * here) /
                   (12.0 * h * h);
        });
        const std::array<Estimate, 5> shifted{
            delta,
            Estimate{0.01 * (second.value - delta.value), 0.01 * (second.doubt + delta.doubt)},
            by(0.04 * problem.volatility,
               [](DividendProblem& p, const double h) { p.volatility += h; }),
            by(0.1 * first_date(problem),
               [](DividendProblem& p, const double h) {
                   p.maturity -= h;
                   for (CashDividend& dividend : p.dividends) {
                       dividend.ex_time -= h;
                   }
               }),
            by(0.04 * problem.rate, [](DividendProblem& p, const double h) { p.rate += h; })};
        const AllGreeks own = put.quote();
        const std::array<double, 5> exact{own.delta, 0.01 * spot * own.gamma, own.vega / spot,
                                          own.theta / spot, own.rho / spot};
        constexpr std::array<double, 5> units{1.0, 1.0, 1.0, 1.0 / 365.0, 0.01};
        for (std::size_t k = 0; k < names.size(); ++k) {
            if (units[k] * shifted[k].doubt < allowed[k]) {
                errors[k].add(units[k] * (exact[k] - shifted[k].value));
            }
        }
    }
    for (std::size_t k = 0; k < names.size(); ++k) {
        // The rest are puts where the estimates depend on the shift, because one of them crosses a
        // kink. A few more kinks are too close to notice.
        expect_true(errors[k].count() > static_cast<std::size_t>(0.98 * puts), names[k]);
        expect_near(errors[k].most_of(0.99), 0.0, allowed[k], names[k]);
    }
}

}  // namespace

int main() {
    return run_tests({
        {"european_puts_match_direct_integration", european_puts_match_direct_integration},
        {"prices_match_the_solver", prices_match_the_solver},
        {"any_weights_give_a_price", any_weights_give_a_price},
        {"prices_have_no_jumps", prices_have_no_jumps},
        {"the_known_error_fades", the_known_error_fades},
        {"greeks_match_shifted_inputs", greeks_match_shifted_inputs},
    });
}
