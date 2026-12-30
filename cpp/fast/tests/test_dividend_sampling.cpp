// The random options on stocks with cash dividends.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "../apps/dividend_sampling.hpp"
#include "check.hpp"

namespace {

using dp::fast::DividendProblem;

constexpr DividendRange promised{.volatility = {0.05, 1.0},
                                 .maturity = {1.0 / 365.0, 3.0},
                                 .deviation = 1.0,
                                 .rate = {0.005, 0.08},
                                 .borrow_cost = {0.0, 0.5},
                                 .dividends = 12,
                                 .dividend = {0.0005, 0.03},
                                 .all_dividends = 0.1,
                                 .zero_spot = 3.0,
                                 .small = 0.7,
                                 .large = 1.0,
                                 .spot = {0.5, 2.0},
                                 .less_borrow_cost = false};
const std::vector<double> intervals{1.0 / 12.0, 0.25, 0.5, 1.0};
const std::vector<DividendStratum> strata = {
    {.weight = 0.7,
     .rate = {0.005, 0.08},
     .no_borrow_cost = 0.25,
     .borrow_cost = {0.0, 0.5},
     .volatility = {0.05, 1.0},
     .maturity = {1.0 / 365.0, 3.0},
     .paid = 0.8,
     .dates_vary = 0.1,
     .amounts_vary = 0.5,
     .of_interest = true,
     .dividend = {0.02, 6.0},
     .intervals = intervals},
    {.weight = 0.3,
     .rate = {0.03, 0.05},
     .no_borrow_cost = 1.0,
     .borrow_cost = {0.0, 0.5},
     .volatility = {0.1, 0.3},
     .maturity = {0.5, 1.0},
     .paid = 1.0,
     .dates_vary = 0.0,
     .amounts_vary = 0.0,
     .of_interest = false,
     .dividend = {0.01, 0.02},
     .intervals = {0.25}},
};

// The promised range as the specification of task 10C states it.
void expect_promised(const DividendProblem& problem, const std::vector<double>& spots) {
    const double deviation = problem.volatility * std::sqrt(problem.maturity);
    expect_true(problem.volatility >= 0.05 && problem.volatility <= 1.0, "volatility");
    expect_true(problem.maturity >= 1.0 / 365.0 && problem.maturity <= 3.0, "maturity");
    expect_true(deviation <= 1.0, "volatility times the root of the time to expiry");
    expect_true(problem.rate >= 0.005 && problem.rate <= 0.08, "rate");
    expect_true(problem.yield >= 0.0 && problem.yield <= 0.5 * problem.rate, "borrow cost");
    expect_true(problem.dividends.size() <= 12U, "number of dividends");
    double before = 0.0;
    double paid = 0.0;
    int small = 0;
    int large = 0;
    for (const auto& [date, amount] : problem.dividends) {
        const double interest = std::expm1(problem.rate * (date - before));
        expect_true(date >= before + closest_date * 0.999, "the dividends are sorted");
        expect_true(amount >= 0.0005 && amount <= 0.03, "size of a dividend");
        small += before == 0.0 || amount <= 0.7 * interest + 1e-12 ? 1 : 0;
        large += amount > interest - 1e-12 ? 1 : 0;
        paid += amount;
        before = date;
    }
    const int count = static_cast<int>(problem.dividends.size());
    expect_true(small == count || large == count, "dividends relative to the interest");
    expect_true(before <= problem.maturity - 0.999 * closest_date || count == 0,
                "every dividend is paid before expiry");
    const double most = std::min(0.1, std::exp(-3.0 * deviation));
    for (const double spot : spots) {
        expect_true(spot > 0.499999 && spot < 2.000001, "spot");
        expect_true(paid <= most * spot * (1.0 + 1e-12), "all dividends relative to the spot");
        expect_true(std::abs(std::log(spot)) <= 5.0 * deviation + paid + 1e-12,
                    "a spot within five standard deviations");
    }
}

void every_problem_is_promised() {
    int no_borrow_cost = 0;
    int several = 0;
    int second = 0;
    constexpr int count = 20'000;
    for (int row = 0; row < count; ++row) {
        const auto [problem, spots, stratum] =
            sample(strata, promised, 3U, RowRandom(1U, 2U, static_cast<std::uint64_t>(row)));
        expect_promised(problem, spots);
        expect_true(spots.size() == 3U, "number of spots");
        no_borrow_cost += stratum == 0U && problem.yield == 0.0 ? 1 : 0;
        several += problem.dividends.size() > 1U ? 1 : 0;
        second += stratum == 1U ? 1 : 0;
        if (stratum == 1U) {
            const std::size_t paid = problem.dividends.size();
            expect_true(paid >= 1U && paid <= 4U, "a dividend every quarter, for at most a year");
        }
    }
    expect_near(static_cast<double>(second) / count, 0.3, 0.02, "weight of a stratum");
    expect_near(static_cast<double>(no_borrow_cost) / (count - second), 0.25, 0.02,
                "share without a borrow cost");
    expect_true(several > count / 4, "many problems have several dividends");
}

void corners_are_at_the_ends() {
    for (int row = 0; row < 5'000; ++row) {
        const auto [problem, spots, stratum] =
            sample_corner(intervals, promised, RowRandom(1U, 3U, static_cast<std::uint64_t>(row)));
        expect_promised(problem, spots);
        expect_true(problem.rate == 0.005 || problem.rate == 0.08, "rate at an end");
        const double deviation = problem.volatility * std::sqrt(problem.maturity);
        expect_true(problem.volatility == 0.05 || problem.volatility == 1.0 || deviation > 0.99999,
                    "volatility at an end");
        expect_true(!problem.dividends.empty(), "every corner has a dividend");
    }
}

// The dividends of the dataset are small compared with what exercise earns, after the borrow cost.
void the_borrow_cost_can_count() {
    DividendRange net = promised;
    net.less_borrow_cost = true;
    // The largest dividend of a problem, except the first one, as a share of what exercise earns.
    // And whether every dividend is worth more than the interest.
    const auto largest = [](const DividendProblem& problem) {
        double share = 0.0;
        double before = 0.0;
        bool large = !problem.dividends.empty();
        for (const auto& [date, amount] : problem.dividends) {
            const double interest = std::expm1(problem.rate * (date - before));
            const double cost = std::expm1(problem.yield * (date - before));
            share = before > 0.0 ? std::max(share, amount / (interest - cost)) : share;
            large = large && amount > interest;
            before = date;
        }
        return large ? 0.0 : share;
    };
    int more = 0;
    double most = 0.0;
    double corner = 0.0;
    for (int row = 0; row < 5'000; ++row) {
        const RowRandom random(1U, 5U, static_cast<std::uint64_t>(row));
        more += largest(sample(strata, promised, 1U, random).problem) > 0.7 ? 1 : 0;
        const DividendSample drawn = sample(strata, net, 1U, random);
        expect_promised(drawn.problem, drawn.spots);
        most = std::max(most, largest(drawn.problem));
        corner = std::max(corner, largest(sample_corner(intervals, net, random).problem));
    }
    expect_true(more > 50, "otherwise, some dividends take more of it");
    expect_true(most > 0.6 && most < 0.7 + 1e-9, "largest share of a dividend");
    expect_near(corner, 0.7 * 0.999, 1e-9, "largest share at a corner");
}

// The stress set lies around the promised range.
void problems_can_lie_outside_an_inner_range() {
    DividendRange wider = promised;
    wider.volatility = {0.04, 1.25};
    wider.rate = {0.0025, 0.1};
    wider.dividends = 14;
    std::vector<DividendStratum> wider_strata = strata;
    wider_strata.front().volatility = wider.volatility;
    wider_strata.front().rate = wider.rate;
    const auto is_promised = [](const DividendProblem& problem) {
        try {
            expect_promised(problem, {});
        } catch (const std::runtime_error&) {
            return false;
        }
        return true;
    };
    int inside = 0;
    for (int row = 0; row < 5'000; ++row) {
        const RowRandom random(1U, 4U, static_cast<std::uint64_t>(row));
        inside += is_promised(sample(wider_strata, wider, 1U, random).problem) ? 1 : 0;
        const DividendSample outer = sample({wider_strata.front()}, wider, 1U, random, promised);
        expect_true(allowed(wider, outer.problem), "within the wider range");
        expect_true(!is_promised(outer.problem), "outside the promised range");
    }
    expect_true(inside > 2'000, "without an inner range, many problems are promised");
}

// A dataset is defined by its random problems, so they may never change, on any machine.
void same_problems_everywhere() {
    const auto [problem, spots, stratum] = sample(strata, promised, 1U, RowRandom(1U, 2U, 3U));
    std::string text;
    const auto add = [&](const double value) {
        char digits[40];
        std::snprintf(digits, sizeof(digits), "%a ", value);
        text += digits;
    };
    add(problem.rate);
    add(problem.volatility);
    add(problem.maturity);
    add(problem.dividends.back().ex_time);
    add(problem.dividends.back().amount);
    add(spots.front());
    expect_true(text ==
                    "0x1.137d771b34478p-4 0x1.b92b30be92d2cp-2 0x1.4ee9574871ea6p+1 "
                    "0x1.2fa5c968cd2c9p+1 0x1.1875ef0139bdfp-8 0x1.60b69068a2227p+0 ",
                "other digits: " + text);
}

}  // namespace

int main() {
    return run_tests(
        {{"every problem is promised", every_problem_is_promised},
         {"corners are at the ends", corners_are_at_the_ends},
         {"the borrow cost can count", the_borrow_cost_can_count},
         {"problems can lie outside an inner range", problems_can_lie_outside_an_inner_range},
         {"same problems everywhere", same_problems_everywhere}});
}
