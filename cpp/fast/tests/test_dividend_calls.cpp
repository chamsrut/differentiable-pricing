// The labels of calls in the dataset for cash dividends.

#include <cmath>
#include <string>

#include "../apps/dividend_changes.hpp"
#include "check.hpp"
#include "dp/black_scholes.hpp"
#include "dp/fast/dividend_put.hpp"

namespace {

using dp::fast::AllGreeks;
using dp::fast::DividendProblem;

constexpr int grid = 1600;

void expect_close(const AllGreeks& actual, const AllGreeks& expected, const AllGreeks& tolerance,
                  const std::string& name) {
    expect_near(actual.price, expected.price, tolerance.price, name + ", price");
    expect_near(actual.delta, expected.delta, tolerance.delta, name + ", delta");
    expect_near(actual.gamma, expected.gamma, tolerance.gamma, name + ", gamma");
    expect_near(actual.vega, expected.vega, tolerance.vega, name + ", vega");
    expect_near(actual.theta, expected.theta, tolerance.theta, name + ", theta");
    expect_near(actual.rho, expected.rho, tolerance.rho, name + ", rho");
}

// Nobody exercises these early, so the formula of Black and Scholes is exact.
void calls_without_dividends() {
    for (const DividendProblem& problem :
         {DividendProblem{0.05, 0.0, 0.2, 1.0, {}}, DividendProblem{0.02, 0.0, 0.8, 1.5, {}},
          DividendProblem{0.08, 0.0, 0.05, 1.0 / 365.0, {}}}) {
        for (const double deviations : {-0.6, 0.0, 0.6}) {
            const double spread = problem.volatility * std::sqrt(problem.maturity);
            const double spot = std::exp(deviations * spread);
            const dp::BlackScholesResult exact = dp::black_scholes(
                dp::OptionType::call,
                {spot, 1.0, problem.maturity, problem.rate, 0.0, problem.volatility});
            // A tenth of each limit of task 10C. Gamma is limited for a move of 1%, theta for a
            // day, and rho for a percentage point.
            expect_close(
                call_greeks(problem, spot, grid),
                {exact.price, exact.delta, exact.gamma, exact.vega, exact.theta, exact.rho},
                {3e-7, 1e-5, 3e-5 / 0.01, 2e-5, 1e-7 * 365.0, 1e-6 / 0.01},
                "volatility " + std::to_string(problem.volatility) + ", spot " +
                    std::to_string(spot));
        }
    }
}

// With a dividend and a borrow cost, theta from the equation agrees with a price on the next day.
void theta_with_a_dividend() {
    const DividendProblem problem{0.05, 0.01, 0.3, 0.75, {{0.3, 0.02}}};
    for (const double spot : {0.8, 1.0, 1.3}) {
        const double day = 1.0 / 365.0;
        const auto price = [&](const double shift) {
            return pde(dp::OptionType::call, later(problem, shift), spot, grid).price;
        };
        const AllGreeks greeks = call_greeks(problem, spot, grid);
        expect_near(greeks.theta * day, 0.5 * (price(day) - price(-day)), 1e-7,
                    "theta at the spot " + std::to_string(spot));
        expect_true(greeks.gamma > 0.0 && greeks.vega > 0.0 && greeks.rho > 0.0, "signs");
    }
}

// Far in the money, the interest on the strike is worth less than the borrow cost of the stock.
void an_exercised_call() {
    const DividendProblem problem{0.05, 0.04, 0.2, 1.0, {}};
    const AllGreeks greeks = call_greeks(problem, 1.9, grid);
    expect_close(greeks, {0.9, 1.0, 0.0, 0.0, 0.0, 0.0}, {1e-9, 1e-6, 0.0, 1e-6, 0.0, 1e-5},
                 "an exercised call");
}

}  // namespace

int main() {
    return run_tests({{"calls without dividends", calls_without_dividends},
                      {"theta with a dividend", theta_with_a_dividend},
                      {"an exercised call", an_exercised_call}});
}
