#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/dividend_put.hpp"
#include "dp/fast/pde.hpp"
#include "dp/fast/simd.hpp"

namespace {

using dp::fast::AllGreeks;
using dp::fast::Contract;
using dp::fast::dividend_put_labels;
using dp::fast::dividend_put_reference;
using dp::fast::DividendProblem;
using dp::fast::DividendPut;

// Equal dividends, spaced evenly.
[[nodiscard]] DividendProblem problem(const double rate, const double yield,
                                      const double volatility, const int dividends,
                                      const double first, const double gap, const double amount,
                                      const double after_last) {
    DividendProblem result{rate, yield, volatility, 0.0, {}};
    for (int index = 0; index < dividends; ++index) {
        result.dividends.push_back({first + index * gap, amount});
    }
    result.maturity = (dividends == 0 ? 0.0 : result.dividends.back().ex_time) + after_last;
    return result;
}

[[nodiscard]] Contract put(const DividendProblem& problem, const double spot) {
    return {dp::OptionType::put,
            {spot, 1.0, problem.maturity, problem.rate, problem.yield, problem.volatility}};
}

struct Case {
    std::string name;
    DividendProblem problem;
};

// The last three are hard: a dividend is due tomorrow, the yield is above the rate, and a large
// dividend shortly before expiry may be worth more than the stock.
[[nodiscard]] std::vector<Case> cases() {
    return {
        {"one dividend", problem(0.04, 0.005, 0.2, 1, 0.1, 0.25, 0.0035, 0.15)},
        {"four dividends", problem(0.04, 0.005, 0.2, 4, 0.1, 0.25, 0.0035, 0.15)},
        {"twelve dividends", problem(0.06, 0.0, 0.1, 12, 0.003, 1.0 / 12.0, 0.002, 0.006)},
        {"no exercise before the last ex-date", problem(0.01, 0.0, 0.3, 4, 0.2, 0.25, 0.01, 0.1)},
        {"a dividend due tomorrow", problem(0.08, 0.04, 0.05, 3, 1.0 / 365.0, 1.0, 0.03, 0.0055)},
        {"a yield above the rate", problem(0.03, 0.05, 0.25, 2, 0.2, 0.5, 0.004, 0.3)},
        {"a dividend above the stock", problem(0.05, 0.02, 1.0, 1, 0.95, 0.25, 0.03, 0.05)},
    };
}

// The solver has to agree with the one that task 10A made for a continuous yield.
void without_dividends() {
    dp::fast::AloPricer alo(dp::fast::alo_reference);
    for (const auto& [rate, yield, volatility, maturity] :
         {std::array{0.04, 0.02, 0.3, 1.0}, std::array{0.04, 0.0, 0.3, 1.0},
          std::array{0.08, 0.0, 0.2, 0.25}, std::array{0.05, 0.08, 0.25, 1.0},
          std::array{0.005, 0.001, 0.6, 2.5}, std::array{0.08, 0.04, 0.05, 1.0 / 365.0}}) {
        const DividendProblem same{rate, yield, volatility, maturity, {}};
        const double step = volatility * std::sqrt(maturity);
        const std::vector<double> spots{std::exp(-0.6 * step), 1.0, std::exp(0.8 * step)};
        const std::vector<AllGreeks> found = dividend_put_greeks(same, spots, dividend_put_labels);
        for (std::size_t index = 0; index < spots.size(); ++index) {
            const Contract contract = put(same, spots[index]);
            dp::fast::Greeks expected{};
            alo.greeks({&contract, 1U}, &expected);
            const std::string name = "without dividends, volatility " + std::to_string(volatility);
            expect_near(found[index].price, expected.price, 5e-11, name + ", price");
            expect_near(found[index].delta, expected.delta, 2e-9, name + ", delta");
            expect_near(found[index].vega, expected.vega, 2e-7, name + ", vega");
        }
    }
}

// The PDE shares nothing with the solver but the model.
void with_dividends() {
    for (const auto& [name, hard] : cases()) {
        const DividendPut solution(hard, dividend_put_labels);
        expect_true(solution.converged(), name + ": not converged");
        for (const double spot : {0.7, 1.0, 1.1}) {
            const auto grid = dp::fast::pde(put(hard, spot), {1600, 800}, hard.dividends);
            const auto [price, delta, gamma, theta] = solution.at(spot);
            expect_near(price, grid.price, 5e-7, name + ", price");
            expect_near(delta, grid.delta, 1e-5, name + ", delta");
        }
    }
}

void finer_settings_change_nothing() {
    for (const auto& [name, hard] : cases()) {
        const DividendPut labels(hard, dividend_put_labels);
        const DividendPut reference(hard, dividend_put_reference);
        expect_true(reference.converged(), name + ": reference not converged");
        for (const double spot : {0.5, 0.7, 1.0, 1.1, 1.6}) {
            const auto left = labels.at(spot);
            const auto right = reference.at(spot);
            expect_near(left.price, right.price, 1e-12, name + ", price");
            expect_near(left.delta, right.delta, 2e-10, name + ", delta");
            expect_near(left.gamma, right.gamma, 1e-8, name + ", gamma");
            expect_near(left.theta, right.theta, 1e-10, name + ", theta");
        }
    }
}

// On the boundary, holding is worth as much as exercise, and just above it slightly more.
void boundary_of_today() {
    for (const auto& [name, hard] : cases()) {
        const DividendPut solution(hard, dividend_put_labels);
        const double left = hard.dividends.front().ex_time;
        const double boundary = std::exp(solution.log_boundary(0, left));
        if (boundary < DividendPut::lowest_spot) {
            continue;
        }
        const double close = 1e-7 * hard.volatility;
        const auto below = solution.at(boundary * (1.0 - close));
        const auto above = solution.at(boundary * (1.0 + close));
        expect_near(below.price, 1.0 - boundary * (1.0 - close), 1e-15, name + ", exercise value");
        expect_near(below.delta, -1.0, 0.0, name + ", delta when exercised");
        expect_near(above.price, 1.0 - boundary * (1.0 + close), 1e-14, name + ", value");
        expect_near(above.delta, -1.0, 1e-6, name + ", delta");
        expect_near(above.theta, 0.0, 5e-5, name + ", theta");
        expect_true(above.gamma > 0.0, name + ": no gamma above the boundary");
    }
}

void where_exercise_does_not_pay() {
    const double never = -std::numeric_limits<double>::infinity();
    // Each dividend is worth more than the interest between two ex-dates.
    const DividendPut large(problem(0.01, 0.0, 0.3, 4, 0.2, 0.25, 0.01, 0.1), dividend_put_labels);
    for (std::size_t period = 0; period < 4; ++period) {
        expect_true(large.log_boundary(period, 0.2) == never, "exercise before a large dividend");
    }
    expect_true(large.log_boundary(4, 0.1) > -1.0, "no exercise after the last dividend");
    // Within ln(1 + 0.0035) / 0.04 = 0.087 years before an ex-date, waiting for it pays.
    const DividendPut small(problem(0.04, 0.0, 0.2, 4, 0.1, 0.25, 0.0035, 0.15),
                            dividend_put_labels);
    expect_true(small.log_boundary(1, 0.087) == never, "exercise shortly before a dividend");
    expect_true(small.log_boundary(1, 0.09) > -1.0, "no exercise long before a dividend");
}

// Delta, gamma, and theta follow from one solution. They have to be the derivatives of its price.
void greeks_are_derivatives() {
    for (const auto& [name, hard] : cases()) {
        const DividendPut solution(hard, dividend_put_labels);
        const double shift = std::min(1e-4, 0.05 * hard.dividends.front().ex_time);
        DividendProblem later = hard;
        DividendProblem earlier = hard;
        later.maturity -= shift;
        earlier.maturity += shift;
        for (std::size_t index = 0; index < hard.dividends.size(); ++index) {
            later.dividends[index].ex_time -= shift;
            earlier.dividends[index].ex_time += shift;
        }
        const DividendPut tomorrow(later, dividend_put_labels);
        const DividendPut yesterday(earlier, dividend_put_labels);
        for (const double spot : {0.99, 1.0, 1.05}) {
            const double step = 1e-3 * hard.volatility;
            const auto here = solution.at(spot);
            const auto up = solution.at(spot + step);
            const auto down = solution.at(spot - step);
            expect_near(here.delta, (up.price - down.price) / (2.0 * step), 5e-6, name + ", delta");
            expect_near(here.gamma, (up.delta - down.delta) / (2.0 * step),
                        1e-5 * (1.0 + here.gamma), name + ", gamma");
            const double change = tomorrow.at(spot).price - yesterday.at(spot).price;
            expect_near(here.theta, change / (2.0 * shift), 3e-6, name + ", theta");
        }
    }
}

void vega_and_rho() {
    const std::vector<double> spots{0.9, 1.0, 1.1};
    for (const auto& [name, hard] : cases()) {
        const std::vector<AllGreeks> found = dividend_put_greeks(hard, spots, dividend_put_labels);
        const auto price = [&, &hard = hard](const double spot, const double volatility,
                                             const double rate) {
            DividendProblem shifted = hard;
            shifted.volatility += volatility;
            shifted.rate += rate;
            return dp::fast::pde(put(shifted, spot), {1600, 800}, shifted.dividends).price;
        };
        for (std::size_t index = 0; index < spots.size(); ++index) {
            const double spot = spots[index];
            const double more = 0.005 * hard.volatility;
            expect_near(found[index].vega,
                        (price(spot, more, 0.0) - price(spot, -more, 0.0)) / (2.0 * more), 5e-4,
                        name + ", vega");
            expect_near(found[index].rho, (price(spot, 0.0, 2e-4) - price(spot, 0.0, -2e-4)) / 4e-4,
                        5e-4, name + ", rho");
        }
    }
}

// Here, the dividend is worth almost as much as the interest until then, and the stock hardly
// moves. So the put is certainly exercised, either now or right after the dividend. Rho jumps
// between them, within about 1e-5 of the boundary.
void rho_where_it_jumps() {
    const double date = 0.15;
    const double amount = 0.0027939;
    const DividendProblem close = problem(0.02, 0.002, 0.05, 1, date, 0.25, amount, 1.0);
    const double boundary = std::exp(DividendPut(close, dividend_put_labels).log_boundary(0, date));
    expect_near(boundary, 0.7, 0.01, "the boundary between now and later");
    const std::vector<double> spots{boundary * (1.0 - 3e-4), boundary * (1.0 + 3e-4)};
    const std::vector<AllGreeks> found = dividend_put_greeks(close, spots, dividend_put_labels);
    expect_true(found[0].rho == 0.0, "exercised now");
    expect_near(found[1].rho, -date * (1.0 + amount) * std::exp(-0.02 * date), 1e-6,
                "exercised after the dividend");
}

// The labels must not depend on the machine.
void same_digits_everywhere() {
    if constexpr (dp::fast::portable) {
        const std::vector<double> spots{0.95};
        const DividendProblem hard = cases()[1].problem;
        const AllGreeks found = dividend_put_greeks(hard, spots, dividend_put_labels)[0];
        char text[200];
        std::snprintf(text, sizeof(text), "%a %a %a %a %a %a", found.price, found.delta,
                      found.gamma, found.vega, found.theta, found.rho);
        expect_true(std::string(text) ==
                        "0x1.856124575177p-4 -0x1.182e6c747b243p-1 0x1.276e62d22eb5ep+1 "
                        "0x1.76b6fd36ffcbfp-2 -0x1.42268bdf970cfp-6 -0x1.adb168172cd27p-2",
                    std::string("other digits: ") + text);
    }
}

void refuses_invalid_input() {
    const auto refuses = [](const DividendProblem& wrong, const std::string& what) {
        expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(DividendPut(wrong, dividend_put_labels)); }, what);
    };
    const DividendProblem fine = problem(0.04, 0.0, 0.2, 2, 0.1, 0.25, 0.0035, 0.15);
    for (const double wrong : {0.0, -0.01, std::nan(""), std::numeric_limits<double>::infinity()}) {
        DividendProblem broken = fine;
        broken.rate = wrong;
        refuses(broken, "rate");
        broken = fine;
        broken.volatility = wrong;
        refuses(broken, "volatility");
        broken = fine;
        broken.maturity = wrong;
        refuses(broken, "maturity");
        broken = fine;
        broken.dividends[1].amount = wrong;
        refuses(broken, "dividend");
    }
    DividendProblem broken = fine;
    broken.yield = -0.01;
    refuses(broken, "negative yield");
    broken = fine;
    std::swap(broken.dividends[0], broken.dividends[1]);
    refuses(broken, "dividends in the wrong order");
    broken = fine;
    broken.dividends[1].ex_time = broken.maturity;
    refuses(broken, "dividend at expiry");
    const DividendPut solution(fine, dividend_put_labels);
    for (const double spot : {0.3, 3.0, std::nan("")}) {
        expect_throws<std::invalid_argument>([&] { static_cast<void>(solution.at(spot)); }, "spot");
    }
}

}  // namespace

int main() {
    return run_tests({{"without dividends", without_dividends},
                      {"with dividends", with_dividends},
                      {"finer settings change nothing", finer_settings_change_nothing},
                      {"boundary of today", boundary_of_today},
                      {"where exercise does not pay", where_exercise_does_not_pay},
                      {"Greeks are derivatives", greeks_are_derivatives},
                      {"vega and rho", vega_and_rho},
                      {"rho where it jumps", rho_where_it_jumps},
                      {"same digits everywhere", same_digits_everywhere},
                      {"refuses invalid input", refuses_invalid_input}});
}
