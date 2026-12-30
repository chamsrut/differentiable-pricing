// Tests of American calls on stocks with cash dividends (task 10C).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/call_steps.hpp"
#include "../src/dividend_range.hpp"
#include "check.hpp"
#include "dividend_problems.hpp"
#include "dp/fast/pde.hpp"

namespace {

using dp::fast::AllGreeks;
using dp::fast::as_judged;
using dp::fast::DividendProblem;
using dp::fast::ExpiryTerms;
using dp::fast::stepped_call;

// The limits of task 10C for the errors of a price and its Greeks, in the units of as_judged().
constexpr std::array<double, 6> limits{3e-6, 1e-4, 3e-4, 2e-4, 1e-6, 1e-5};
const std::array<std::string, 6> names{"price", "delta", "gamma", "vega", "theta", "rho"};

struct Call {
    DividendProblem problem;
    double spot;
    std::string name;
};

// Random problems, every third one at a corner of the range.
std::vector<Call> random_calls(const std::uint64_t count) {
    const DividendRequest request = random_problems(3);
    std::vector<Call> calls;
    for (std::uint64_t row = 0; row < count; ++row) {
        const DividendSample drawn = sample_row(request, row);
        for (const double spot : drawn.spots) {
            calls.push_back({drawn.problem, spot,
                             "problem " + std::to_string(row) + ", spot " + std::to_string(spot)});
        }
    }
    return calls;
}

double price(const DividendProblem& problem, const double spot) {
    return stepped_call<false>(terms_of(problem), spot, 1.0, problem.volatility);
}
AllGreeks greeks(const DividendProblem& problem, const double spot) {
    return stepped_call<true>(terms_of(problem), spot, 1.0, problem.volatility);
}
double left_out(const DividendProblem& problem, const double spot) {
    return dp::fast::borrow_cost_bound<false>(terms_of(problem), spot, 1.0, problem.volatility);
}
double from_pde(const DividendProblem& problem, const double spot, const int space) {
    return dp::fast::pde(
               {dp::OptionType::call,
                {spot, 1.0, problem.maturity, problem.rate, problem.yield, problem.volatility}},
               {space, space / 2}, problem.dividends)
        .price;
}

// The PDE also exercises between two ex-dates. That is worth nothing without a borrow cost, and
// otherwise at most what the bound says.
void calls_agree_with_the_pde() {
    std::size_t inside = 0;
    std::size_t outside = 0;
    for (const Call& call : random_calls(150)) {
        const double fine = from_pde(call.problem, call.spot, 1600);
        const double more = fine - price(call.problem, call.spot);
        const double bound = left_out(call.problem, call.spot) * call.spot;
        const double tolerance = 1.5e-6 * call.spot;
        expect_true(more >= -tolerance && more <= bound + tolerance,
                    call.name + ": the PDE gives " + std::to_string(1e6 * more) +
                        " millionths more, and the bound is " + std::to_string(1e6 * bound));
        inside += bound <= 1e-7 * call.spot ? 1U : 0U;
        outside += more > 1e-5 * call.spot ? 1U : 0U;
    }
    // Both cases have to be there, or this test would prove little.
    expect_true(inside > 150 && outside > 10, "the calls are not varied enough");
}

// Without dividends, nobody exercises, so it is the formula of Black and Scholes.
void a_call_without_dividends_is_european() {
    const DividendProblem problem{0.05, 0.01, 0.2, 1.5, {}};
    const AllGreeks all = greeks(problem, 1.1);
    const double deviation = 0.2 * std::sqrt(1.5);
    const double d1 = (std::log(1.1) + 0.04 * 1.5) / deviation + 0.5 * deviation;
    const auto cdf = [](const double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    const double pdf = std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::acos(-1.0));
    const double stock = 1.1 * std::exp(-0.01 * 1.5);
    const double cash = std::exp(-0.05 * 1.5) * cdf(d1 - deviation);
    expect_near(all.price, stock * cdf(d1) - cash, 1e-11, "price");
    expect_near(all.delta, std::exp(-0.01 * 1.5) * cdf(d1), 1e-11, "delta");
    expect_near(all.gamma, std::exp(-0.01 * 1.5) * pdf / (1.1 * deviation), 1e-10, "gamma");
    expect_near(all.vega, stock * pdf * std::sqrt(1.5), 1e-10, "vega");
    expect_near(all.rho, 1.5 * cash, 1e-10, "rho");
    expect_near(all.theta,
                -0.5 * stock * pdf * 0.2 / std::sqrt(1.5) + 0.01 * stock * cdf(d1) - 0.05 * cash,
                1e-10, "theta");
}

// The central difference of a function around zero, and whether another step gives almost the same.
struct Slope {
    double value;
    bool smooth;
};
template <class Function>
Slope slope_of(const Function& function, const double step, const double tolerance) {
    const auto with = [&](const double by) {
        return (8.0 * (function(by) - function(-by)) - (function(2.0 * by) - function(-2.0 * by))) /
               (12.0 * by);
    };
    const double value = with(step);
    return {value, std::abs(value - with(0.4 * step)) < tolerance};
}

// The Greeks from shifted inputs, and which of them can be trusted.
struct Shifted {
    AllGreeks greeks;
    std::array<bool, 6> smooth;
};
Shifted shifted_greeks(const DividendProblem& here, const double spot) {
    const double first = here.dividends.empty() ? here.maturity : here.dividends[0].ex_time;
    // In units of the Greeks, a tenth of each limit.
    const Slope delta = slope_of([&](const double by) { return price(here, spot * std::exp(by)); },
                                 0.05 * here.volatility * std::sqrt(first), 0.1 * limits[1] * spot);
    const Slope curve =
        slope_of([&](const double by) { return greeks(here, spot * std::exp(by)).delta; },
                 0.05 * here.volatility * std::sqrt(first), 10.0 * limits[2]);
    const auto changed = [&](const auto& change) {
        return [&, change](const double by) {
            DividendProblem other = here;
            change(other, by);
            return price(other, spot);
        };
    };
    const Slope vega =
        slope_of(changed([](DividendProblem& other, const double by) { other.volatility += by; }),
                 0.005 * here.volatility, 0.1 * limits[3] * spot);
    const Slope theta = slope_of(changed([](DividendProblem& other, const double by) {
                                     other.maturity -= by;
                                     for (dp::CashDividend& dividend : other.dividends) {
                                         dividend.ex_time -= by;
                                     }
                                 }),
                                 0.02 * first, 36.5 * limits[4] * spot);
    const Slope rho =
        slope_of(changed([](DividendProblem& other, const double by) { other.rate += by; }), 1e-5,
                 10.0 * limits[5] * spot);
    return {{price(here, spot), delta.value / spot, curve.value / spot, vega.value, theta.value,
             rho.value},
            {true, delta.smooth, curve.smooth, vega.smooth, theta.smooth, rho.smooth}};
}

// All Greeks are derivatives of the price. A central difference is off by the number of points,
// which may change on the way, and it fails where exercise on a date begins to pay. There, rho
// jumps.
void greeks_are_derivatives() {
    std::array<double, 6> squares{};
    std::size_t count = 0;
    std::size_t jumps = 0;
    for (const Call& call : random_calls(400)) {
        const auto [shifted, smooth] = shifted_greeks(call.problem, call.spot);
        const auto exact = as_judged(greeks(call.problem, call.spot), call.spot);
        const auto other = as_judged(shifted, call.spot);
        for (std::size_t k = 0; k < 6; ++k) {
            const double error = (exact[k] - other[k]) / limits[k];
            if (!smooth[k]) {
                ++jumps;
                continue;
            }
            squares[k] += error * error;
            expect_true(std::abs(error) < 0.5, call.name + ": " + names[k] + " differs by " +
                                                   std::to_string(error) +
                                                   " limits from shifted inputs");
        }
        ++count;
    }
    for (std::size_t k = 0; k < 6; ++k) {
        const double share = std::sqrt(squares[k] / static_cast<double>(count));
        expect_true(share < 0.05, names[k] + ": the RMSE is " + std::to_string(share) + " limits");
    }
    expect_true(jumps < count / 50U, std::to_string(jumps) + " slopes could not be compared");
}

// A dividend that is worth more than the interest until expiry brings exercise just before it.
void exercise_pays_before_a_large_dividend() {
    const DividendProblem european{0.03, 0.0, 0.2, 0.5, {{0.4, 0.0029}}};
    const DividendProblem american{0.03, 0.0, 0.2, 0.5, {{0.4, 0.0301}}};
    // Holding to expiry gives a stock without the dividend, and leaves out the interest.
    const auto held = [](const DividendProblem& problem) {
        const auto [date, amount] = problem.dividends[0];
        return 3.0 - amount * std::exp(-problem.rate * date) -
               std::exp(-problem.rate * problem.maturity);
    };
    expect_near(price(european, 3.0), held(european), 1e-9, "nobody exercises before a small one");
    expect_near(price(american, 3.0), 3.0 - std::exp(-0.03 * 0.4), 1e-9, "everybody exercises");
}

void the_strike_is_a_unit() {
    const DividendProblem problem{0.05, 0.01, 0.25, 1.0, {{0.2, 0.02}, {0.7, 0.02}}};
    const AllGreeks one = greeks(problem, 1.2);
    const std::vector<dp::CashDividend> dividends{{0.2, 1.6}, {0.7, 1.6}};
    const AllGreeks other = stepped_call<true>({0.05, 0.01, 1.0, dividends}, 96.0, 80.0, 0.25);
    expect_near(other.price, 80.0 * one.price, 1e-10, "price");
    expect_near(other.delta, one.delta, 1e-12, "delta");
    expect_near(other.gamma, one.gamma / 80.0, 1e-12, "gamma");
    expect_near(other.vega, 80.0 * one.vega, 1e-10, "vega");
    expect_near(other.theta, 80.0 * one.theta, 1e-10, "theta");
    expect_near(other.rho, 80.0 * one.rho, 1e-10, "rho");
}

// Spots, volatilities, and dates far outside the range must not break anything.
void extreme_inputs_give_sensible_prices() {
    const std::vector<dp::CashDividend> two{{0.01, 0.03}, {0.5, 0.2}};
    for (const double volatility : {0.01, 0.2, 3.0}) {
        for (const double maturity : {0.51, 10.0}) {
            double before = 0.0;
            for (const double spot : {0.001, 0.1, 0.5, 1.0, 1.05, 2.0, 50.0}) {
                const ExpiryTerms terms{0.05, 0.0, maturity, two};
                const double here = stepped_call<false>(terms, spot, 1.0, volatility);
                expect_true(here >= before && here <= spot && here >= spot - 1.0 - 1e-12,
                            "volatility " + std::to_string(volatility) + ", spot " +
                                std::to_string(spot) + ": " + std::to_string(here));
                before = here;
            }
        }
    }
}

void wrong_dividends_are_refused() {
    const auto refused = [](const std::vector<dp::CashDividend>& dividends) {
        expect_throws<std::invalid_argument>(
            [&] {
                static_cast<void>(stepped_call<false>({0.05, 0.0, 1.0, dividends}, 1.0, 1.0, 0.2));
            },
            "wrong dividends");
    };
    refused({{0.5, 0.01}, {0.5, 0.01}});
    refused({{0.0, 0.01}});
    refused({{1.0, 0.01}});
    refused({{0.5, -0.01}});
}

}  // namespace

int main() {
    return run_tests({
        {"calls_agree_with_the_pde", calls_agree_with_the_pde},
        {"a_call_without_dividends_is_european", a_call_without_dividends_is_european},
        {"greeks_are_derivatives", greeks_are_derivatives},
        {"exercise_pays_before_a_large_dividend", exercise_pays_before_a_large_dividend},
        {"the_strike_is_a_unit", the_strike_is_a_unit},
        {"extreme_inputs_give_sensible_prices", extreme_inputs_give_sensible_prices},
        {"wrong_dividends_are_refused", wrong_dividends_are_refused},
    });
}
