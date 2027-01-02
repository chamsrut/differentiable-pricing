// Tests of the pricer for any put or call on a stock with cash dividends (task 10C): where the fast
// pricers count, and the change to the PDE.
//
// The network here has random weights, so its prices are far off. That makes the change to the PDE
// easy to see.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/call_steps.hpp"
#include "../src/dividend_option.hpp"
#include "check.hpp"
#include "dividend_problems.hpp"
#include "dp/fast/dividend_put.hpp"
#include "dp/fast/pde.hpp"

namespace {

using dp::OptionType;
using dp::fast::AllGreeks;
using dp::fast::as_judged;
using dp::fast::DividendModel;
using dp::fast::DividendOptionPricer;
using dp::fast::DividendProblem;
using dp::fast::PutRange;
using dp::fast::ShareNumber;

// The limits of task 10C for the errors of a price and its Greeks, in the units of as_judged().
constexpr std::array<double, 6> limits{3e-6, 1e-4, 3e-4, 2e-4, 1e-6, 1e-5};

const DividendModel& model() {
    static const DividendModel file =
        dp::fast::read_dividend_model(std::string(DP_FAST_MODELS) + "/dividends_32");
    return file;
}
const DividendOptionPricer& pricer() {
    static const DividendOptionPricer all(model());
    return all;
}
const PutRange& put_range() {
    static const PutRange range(model().promised, model().trained);
    return range;
}
DividendRange as_range(const std::vector<double>& numbers) {
    std::ostringstream text;
    text.precision(17);
    for (const double number : numbers) {
        text << number << ' ';
    }
    std::istringstream input(text.str());
    DividendRange range{};
    input >> range;
    return range;
}

struct Option {
    DividendProblem problem;
    double spot;
    std::string name;
};
// Random problems of the range in which the network was trained. If `margin` is set, they are not a
// part of the promised range.
std::vector<Option> random_options(const std::uint64_t count, const bool margin) {
    DividendRequest request = random_problems(0);
    const DividendRange promised = as_range(model().promised);
    const DividendRange trained = as_range(model().trained);
    if (margin) {
        for (DividendStratum& stratum : request.strata) {
            stratum.rate = trained.rate;
            stratum.borrow_cost = trained.borrow_cost;
            stratum.volatility = trained.volatility;
            stratum.maturity = trained.maturity;
        }
    }
    std::vector<Option> options;
    for (std::uint64_t row = 0; row < count; ++row) {
        const RowRandom random(78, margin ? 1U : 0U, row);
        const DividendSample drawn = margin ? sample(request.strata, trained, 2, random, promised)
                                            : sample(request.strata, promised, 2, random);
        for (const double spot : drawn.spots) {
            options.push_back({drawn.problem, spot,
                               (margin ? "margin " : "problem ") + std::to_string(row) + ", spot " +
                                   std::to_string(spot)});
        }
    }
    return options;
}

double share_of(const OptionType type, const DividendProblem& problem, const double spot) {
    return type == OptionType::call
               ? dp::fast::share_of_steps<false>(terms_of(problem), spot, 1.0, problem.volatility)
               : put_range().share<false>(terms_of(problem), spot, 1.0, problem.volatility);
}
double price(const OptionType type, const DividendProblem& problem, const double spot) {
    return pricer().quote<false>(type, terms_of(problem), spot, 1.0, problem.volatility).quote;
}

// The first five derivatives of a function of the inputs, by central differences. The order is that
// of ShareNumber: twice the log of the spot, then rate, volatility, and date.
template <class Function>
std::array<double, 5> differences(const Function& function, const DividendProblem& problem,
                                  const double spot, const double step) {
    const auto slope = [&](const auto& shifted, const double by) {
        return (8.0 * (shifted(by) - shifted(-by)) - (shifted(2.0 * by) - shifted(-2.0 * by))) /
               (12.0 * by);
    };
    const auto at = [&](const double by) { return function(problem, spot * std::exp(by)); };
    const auto with = [&](const auto& change) {
        return [&, change](const double by) {
            DividendProblem other = problem;
            change(other, by);
            return function(other, spot);
        };
    };
    const double curve =
        (16.0 * (at(step) + at(-step)) - (at(2.0 * step) + at(-2.0 * step)) - 30.0 * at(0.0)) /
        (12.0 * step * step);
    return {slope(at, step), curve,
            slope(with([](DividendProblem& other, const double by) { other.rate += by; }),
                  step * problem.rate),
            slope(with([](DividendProblem& other, const double by) { other.volatility += by; }),
                  step * problem.volatility),
            slope(with([](DividendProblem& other, const double by) {
                      other.maturity -= by;
                      for (dp::CashDividend& dividend : other.dividends) {
                          dividend.ex_time -= by;
                      }
                  }),
                  0.1 * step * first_date(problem))};
}

// The range of the sampler and that of the pricer are separate code. The pricer has no limits for
// the spot, and it stops at half a standard deviation less for a spot of zero.
void puts_of_the_promised_range_come_from_the_network() {
    for (const Option& option : random_options(3000, false)) {
        expect_near(share_of(OptionType::put, option.problem, option.spot), 1.0, 0.0, option.name);
    }
}
void other_puts_count_less() {
    std::size_t mixed = 0;
    std::size_t whole = 0;
    const DividendRange trained = as_range(model().trained);
    for (const Option& option : random_options(3000, true)) {
        const double share = share_of(OptionType::put, option.problem, option.spot);
        expect_true(share >= 0.0 && share <= 1.0, option.name + ": no share");
        mixed += share > 0.0 && share < 1.0 ? 1U : 0U;
        whole += share == 1.0 ? 1U : 0U;
    }
    expect_true(mixed > 1000, "hardly any put is a mix");
    // Right at the edge, the share rounds to one.
    expect_true(whole < 5, std::to_string(whole) + " puts have a share of one");
    // One step beyond the trained range, nothing is left of the network.
    std::size_t outside = 0;
    for (const Option& option : random_options(1000, true)) {
        for (const auto& change : std::vector<void (*)(DividendProblem&)>{
                 [](DividendProblem& other) { other.volatility = 0.0399; },
                 [](DividendProblem& other) { other.volatility = 1.2501; },
                 [](DividendProblem& other) { other.rate = 0.00249; },
                 [](DividendProblem& other) { other.rate = 0.1001; },
                 [](DividendProblem& other) { other.yield = 0.6001 * other.rate; }}) {
            DividendProblem other = option.problem;
            change(other);
            expect_true(!allowed(trained, other), option.name + ": still in the trained range");
            expect_near(share_of(OptionType::put, other, option.spot), 0.0, 0.0, option.name);
            ++outside;
        }
    }
    expect_true(outside == 10000, "the number of puts");
}

// Each limit on its own, with the numbers of the plan.
void the_limits_are_those_of_the_plan() {
    const DividendProblem inside{0.04, 0.01, 0.2, 1.0, {{0.2, 0.004}, {0.45, 0.004}, {0.7, 0.004}}};
    const auto share = [](const DividendProblem& problem, const double spot = 1.0) {
        return share_of(OptionType::put, problem, spot);
    };
    const auto expect_edges = [&](const std::string& name, const auto& set, const double promised,
                                  const double trained) {
        const auto at = [&](const double value) {
            DividendProblem problem = inside;
            set(problem, value);
            return share(problem);
        };
        const double nudge = 1e-9 * (trained - promised);
        expect_near(at(promised - nudge), 1.0, 0.0, name + ": inside");
        expect_near(at(0.5 * (promised + trained)), 0.5, 1e-9, name + ": in the middle");
        expect_near(at(trained + nudge), 0.0, 0.0, name + ": outside");
    };
    using P = DividendProblem;
    expect_near(share(inside), 1.0, 0.0, "the put itself");
    expect_edges("low volatility", [](P& p, const double x) { p.volatility = x; }, 0.05, 0.04);
    expect_edges(
        "high volatility",
        [](P& p, const double x) {
            p.volatility = x;
            p.maturity = 0.05;
            p.dividends.clear();
        },
        1.0, 1.25);
    expect_edges(
        "long time",
        [](P& p, const double x) {
            p.maturity = x;
            p.dividends.clear();
        },
        3.0, 3.5);
    expect_edges(
        "deviation",
        [](P& p, const double x) {
            p.volatility = 0.8;
            p.maturity = x * x / 0.64;
            p.dividends.clear();
        },
        1.0, 1.2);
    expect_edges(
        "low rate",
        [](P& p, const double x) {
            p.rate = x;
            p.yield = 0.0;
            p.dividends.resize(1);
        },
        0.005, 0.0025);
    expect_edges("high rate", [](P& p, const double x) { p.rate = x; }, 0.08, 0.1);
    expect_edges(
        "borrow cost",
        [](P& p, const double x) {
            p.yield = x * p.rate;
            p.dividends.resize(1);
        },
        0.5, 0.6);
    const auto first = [](P& p, const double x) {
        p.dividends.resize(1);
        p.dividends[0].amount = x;
    };
    expect_edges("small dividend", first, 0.0005, 0.0003);
    expect_edges("large dividend", first, 0.03, 0.035);
    expect_edges(
        "dividend and interest",
        [](P& p, const double x) {
            p.dividends[1].amount = x * (std::exp(0.25 * p.rate) - std::exp(0.25 * p.yield));
        },
        0.7, 0.8);
    // A day is the shortest time, and there is nothing in between.
    P shortest = inside;
    shortest.dividends.clear();
    shortest.maturity = 1.0001 / 365.0;
    expect_near(share(shortest), 1.0, 0.0, "a day");
    shortest.maturity = 0.9999 / 365.0;
    expect_near(share(shortest), 0.0, 0.0, "less than a day");
    // Twelve dividends count, and thirteen do not.
    P many = inside;
    many.dividends.clear();
    many.maturity = 2.8;
    for (int k = 0; k < 13; ++k) {
        expect_near(share(many, 2.0), 1.0, 0.0, std::to_string(k) + " dividends");
        many.dividends.push_back({0.1 + 0.2 * k, 0.002});
    }
    expect_near(share(many, 2.0), 0.0, 0.0, "13 dividends");
    // All dividends together, relative to the spot.
    P together{0.05, 0.0, 0.1, 1.0, {{0.1, 0.03}, {0.99, 0.03}}};
    expect_near(share(together, 0.06 / 0.0999), 1.0, 0.0, "10% of the spot");
    expect_near(share(together, 0.06 / 0.11), 0.5, 1e-9, "11% of the spot");
    expect_near(share(together, 0.06 / 0.1201), 0.0, 0.0, "12% of the spot");
    // For a high volatility, they have to be smaller.
    P volatile_stock{0.05, 0.0, 0.9, 1.0, {{0.5, 0.03}}};
    expect_near(share(volatile_stock, 0.03 * std::exp(2.701)), 1.0, 0.0, "3 deviations");
    expect_near(share(volatile_stock, 0.03 * std::exp(0.9 * 2.75)), 0.5, 1e-9, "2.75 deviations");
    expect_near(share(volatile_stock, 0.03 * std::exp(2.249)), 0.0, 0.0, "2.5 deviations");
    // Dividends above the interest count, too, but not a mixture.
    P large = inside;
    for (dp::CashDividend& dividend : large.dividends) {
        dividend.amount = 1.001 * (std::exp(0.25 * large.rate) - 1.0);
    }
    expect_near(share(large), 1.0, 0.0, "large dividends");
    large.dividends[2].amount = 0.004;
    expect_near(share(large), 0.0, 0.0, "large and small dividends");
}

void shares_have_exact_derivatives() {
    for (const OptionType type : {OptionType::put, OptionType::call}) {
        std::size_t compared = 0;
        for (const Option& option : random_options(6000, true)) {
            const DividendProblem& problem = option.problem;
            const auto function = [&](const DividendProblem& other, const double spot) {
                return share_of(type, other, spot);
            };
            const double value = function(problem, option.spot);
            if (value < 0.02 || value > 0.98) {
                continue;
            }
            const ShareNumber<true> exact =
                type == OptionType::call
                    ? dp::fast::share_of_steps<true>(terms_of(problem), option.spot, 1.0,
                                                     problem.volatility)
                    : put_range().share<true>(terms_of(problem), option.spot, 1.0,
                                              problem.volatility);
            const std::string name = (type == OptionType::call ? "call, " : "put, ") + option.name;
            expect_near(exact.value, value, 1e-12, name);
            const auto slopes = differences(function, problem, option.spot, 1e-4);
            const std::array<double, 5> here{exact.spot[0], exact.spot[1], exact.others[0],
                                             exact.others[1], exact.others[2]};
            for (std::size_t k = 0; k < 5; ++k) {
                expect_near(here[k], slopes[k], 1e-3 * (1.0 + std::abs(slopes[k])),
                            name + ": derivative " + std::to_string(k));
            }
            ++compared;
        }
        expect_true(compared > 100, "only " + std::to_string(compared) + " shares between 0 and 1");
    }
}

// --- The pricer ----------------------------------------------------------------------------------

void inside_the_range_nothing_is_mixed() {
    const dp::fast::DividendPricer network(model());
    // The compiler builds the formulas for the library and for this test, and may round
    // differently.
    constexpr double rounding = 1e-7;
    std::size_t from_pde = 0;
    for (const Option& option : random_options(300, false)) {
        const auto terms = terms_of(option.problem);
        const double volatility = option.problem.volatility;
        const auto put = pricer().quote<true>(OptionType::put, terms, option.spot, 1.0, volatility);
        const AllGreeks expected = network.quote<true>(terms, option.spot, 1.0, volatility);
        expect_near(put.share, 1.0, 0.0, option.name);
        expect_near(put.quote.price, expected.price, rounding, option.name + ": price of the put");
        expect_near(put.quote.rho, expected.rho, rounding, option.name + ": rho of the put");
        // A call may still need the PDE, because of its borrow cost.
        const auto call =
            pricer().quote<false>(OptionType::call, terms, option.spot, 1.0, volatility);
        if (call.share == 1.0) {
            expect_near(call.quote,
                        dp::fast::stepped_call<false>(terms, option.spot, 1.0, volatility),
                        rounding, option.name + ": price of the call");
        } else if (call.share == 0.0) {
            expect_near(
                call.quote,
                dp::fast::pde_quote<false>(OptionType::call, terms, option.spot, 1.0, volatility),
                0.0, option.name + ": price of the call");
            ++from_pde;
        }
    }
    expect_true(from_pde > 10, "hardly any call needs the PDE");
}

// The PDE combines the prices of two grids, and the result may be below what exercising pays.
void no_price_is_below_what_exercising_today_pays() {
    std::vector<dp::CashDividend> dividends;
    for (int k = 0; k < 8; ++k) {
        dividends.push_back({0.05 + 0.25 * k, 0.003});
    }
    const dp::fast::ExpiryTerms terms{0.08, 0.0, 2.0, dividends};
    double lowest = 0.0;
    for (int k = 0; k <= 20; ++k) {
        const double spot = 0.79 + 0.001 * k;
        const double pays = 1.0 - spot;
        const double alone = dp::fast::pde({OptionType::put, {spot, 1.0, 2.0, 0.08, 0.0, 0.2}},
                                           {1'600, 400}, dividends)
                                 .price;
        const double price = dp::fast::pde_quote<false>(OptionType::put, terms, spot, 1.0, 0.2);
        const AllGreeks quote = dp::fast::pde_quote<true>(OptionType::put, terms, spot, 1.0, 0.2);
        lowest = std::min(lowest, alone - pays);
        expect_near(price, std::max(alone, pays), 0.0, "price");
        expect_near(quote.price, price, 0.0, "price with Greeks");
        if (alone < pays) {
            expect_near(quote.delta, -1.0, 0.0, "delta");
            expect_near(quote.vega, 0.0, 0.0, "vega");
        }
    }
    expect_true(lowest < -2e-6, "the PDE is never below what exercising pays");
    // A call on a stock that costs more to borrow than the strike earns.
    lowest = 0.0;
    for (int k = 0; k <= 20; ++k) {
        const double spot = 1.2 + 0.004 * k;
        const dp::fast::ExpiryTerms costly{0.02, 0.09, 2.0, {}};
        const double alone =
            dp::fast::pde({OptionType::call, {spot, 1.0, 2.0, 0.02, 0.09, 0.2}}, {1'600, 400}, {})
                .price;
        const AllGreeks quote = dp::fast::pde_quote<true>(OptionType::call, costly, spot, 1.0, 0.2);
        lowest = std::min(lowest, alone - (spot - 1.0));
        expect_near(quote.price, std::max(alone, spot - 1.0), 0.0, "price of a call");
        if (alone < spot - 1.0) {
            expect_near(quote.delta, 1.0, 0.0, "delta of a call");
            expect_near(quote.vega, 0.0, 0.0, "vega of a call");
        }
    }
    expect_true(lowest < -1e-7, "the PDE is never below what exercising a call pays");
}

// On a grid of 800 intervals, prices of this put are off by up to 1e-5, and one falls by 1e-6
// although the volatility rises.
void a_low_volatility_gets_a_finer_grid() {
    const double rate = 0.0707;
    const double borrow = 0.0088;
    const double maturity = 2.1276;
    const double spot = 0.9791;
    const std::vector<dp::CashDividend> dividends{
        {0.0359, 0.00165}, {0.2871, 0.00149}, {0.5371, 0.0014},
        {0.7951, 0.00152}, {1.0255, 0.00148}, {1.2853, 0.00154},
        {1.5534, 0.00145}, {1.7817, 0.00163}, {2.0104, 0.00162}};
    const dp::fast::ExpiryTerms terms{rate, borrow, maturity, dividends};
    double before = 0.0;
    double coarse = 0.0;
    for (int k = 0; k <= 20; ++k) {
        const double volatility = 0.04 + 0.0005 * k;
        const dp::fast::DividendPut exact({rate, borrow, volatility, maturity, dividends},
                                          dp::fast::dividend_put_reference);
        const double wanted = exact.at(spot).price;
        const double price =
            dp::fast::pde_quote<false>(OptionType::put, terms, spot, 1.0, volatility);
        expect_near(price, wanted, 1.5e-6, "price at a low volatility");
        expect_true(price > before - 1e-7, "a price falls although the volatility rises");
        before = price;
        const dp::fast::Contract put{OptionType::put,
                                     {spot, 1.0, maturity, rate, borrow, volatility}};
        const double other = dp::fast::pde(put, {800, 400}, dividends).price;
        coarse = std::max(coarse, std::abs(other - wanted));
    }
    expect_true(coarse > 5e-6, "a coarse grid would do");
}

void outside_the_range_the_pde_takes_over() {
    // Too many dividends for the formulas, a borrow cost above the rate, and no interest.
    std::vector<dp::CashDividend> many;
    for (int k = 1; k <= 20; ++k) {
        many.push_back({0.045 * k, 0.002});
    }
    for (const DividendProblem& problem : {DividendProblem{0.04, 0.0, 0.3, 1.0, many},
                                           DividendProblem{0.02, 0.05, 0.3, 1.0, {{0.5, 0.01}}},
                                           DividendProblem{0.0, 0.0, 0.3, 1.0, {{0.5, 0.01}}}}) {
        for (const OptionType type : {OptionType::put, OptionType::call}) {
            const auto quote =
                pricer().quote<true>(type, terms_of(problem), 1.05, 1.0, problem.volatility);
            const AllGreeks expected =
                dp::fast::pde_quote<true>(type, terms_of(problem), 1.05, 1.0, problem.volatility);
            expect_near(quote.share, 0.0, 0.0, "share");
            expect_near(quote.quote.price, expected.price, 0.0, "price");
            expect_near(quote.quote.gamma, expected.gamma, 0.0, "gamma");
        }
    }
}

// Calls have both ways, so the PDE's Greeks can be compared with exact ones.
void greeks_of_the_pde_are_close() {
    std::array<double, 6> squares{};
    double count = 0.0;
    for (const Option& option : random_options(60, false)) {
        const auto terms = terms_of(option.problem);
        const double volatility = option.problem.volatility;
        if (dp::fast::share_of_steps<false>(terms, option.spot, 1.0, volatility) < 1.0) {
            continue;
        }
        const auto here = as_judged(
            dp::fast::pde_quote<true>(OptionType::call, terms, option.spot, 1.0, volatility),
            option.spot);
        const auto exact = as_judged(
            dp::fast::stepped_call<true>(terms, option.spot, 1.0, volatility), option.spot);
        for (std::size_t k = 0; k < 6; ++k) {
            const double error = (here[k] - exact[k]) / limits[k];
            squares[k] += error * error;
        }
        ++count;
    }
    for (std::size_t k = 0; k < 6; ++k) {
        const double share = std::sqrt(squares[k] / count);
        expect_true(share < 1.0, "number " + std::to_string(k) + " of the Greeks: the RMSE is " +
                                     std::to_string(share) + " limits");
    }
}

// Where a price is a mix, its Greeks contain the derivatives of the share. This compares that part
// alone, because the Greeks of both pricers have small errors of their own. For the puts here, it
// is many times larger than the limits.
void greeks_of_a_mix_are_derivatives() {
    const dp::fast::DividendPricer network(model());
    for (const OptionType type : {OptionType::put, OptionType::call}) {
        const auto fast = [&]<bool greeks>(const DividendProblem& problem, const double spot) {
            const auto terms = terms_of(problem);
            return type == OptionType::call
                       ? dp::fast::stepped_call<greeks>(terms, spot, 1.0, problem.volatility)
                       : network.quote<greeks>(terms, spot, 1.0, problem.volatility);
        };
        const auto slow = [&]<bool greeks>(const DividendProblem& problem, const double spot) {
            return dp::fast::pde_quote<greeks>(type, terms_of(problem), spot, 1.0,
                                               problem.volatility);
        };
        std::size_t left = 15;
        for (const Option& option : random_options(3000, true)) {
            const DividendProblem& problem = option.problem;
            const double spot = option.spot;
            const double share = share_of(type, problem, spot);
            if (left == 0U || share < 0.1 || share > 0.9) {
                continue;
            }
            const double gap =
                fast.operator()<false>(problem, spot) - slow.operator()<false>(problem, spot);
            if (type == OptionType::put && std::abs(gap) < 1e-3 * spot) {
                continue;
            }
            --left;
            const auto all =
                pricer().quote<true>(type, terms_of(problem), spot, 1.0, problem.volatility);
            expect_near(all.share, share, 1e-12, option.name + ": share");
            const auto mixed = as_judged(all.quote, spot);
            const auto one = as_judged(fast.operator()<true>(problem, spot), spot);
            const auto other = as_judged(slow.operator()<true>(problem, spot), spot);
            // The price less the two parts with a share that stays the same.
            const auto slopes = differences(
                [&](const DividendProblem& changed, const double at) {
                    return price(type, changed, at) - share * fast.operator()<false>(changed, at) -
                           (1.0 - share) * slow.operator()<false>(changed, at);
                },
                problem, spot, 1e-3);
            const auto expected =
                as_judged({0.0, slopes[0] / spot, (slopes[1] - slopes[0]) / (spot * spot),
                           slopes[3], slopes[4], slopes[2]},
                          spot);
            for (std::size_t k = 0; k < 6; ++k) {
                const double here = mixed[k] - share * one[k] - (1.0 - share) * other[k];
                expect_near(here, expected[k], 0.1 * limits[k] + 0.01 * std::abs(expected[k]),
                            (type == OptionType::call ? "call, " : "put, ") + option.name +
                                ": number " + std::to_string(k) + " of the Greeks");
            }
        }
        expect_true(left == 0U, std::to_string(left) + " options are missing");
    }
}

void inputs_without_sense_are_refused() {
    const std::vector<dp::CashDividend> one{{0.5, 0.01}};
    const auto refused = [&](const dp::fast::ExpiryTerms& terms, const double spot,
                             const double volatility, const std::string& name) {
        for (const OptionType type : {OptionType::put, OptionType::call}) {
            expect_throws<std::invalid_argument>(
                [&] {
                    static_cast<void>(pricer().quote<false>(type, terms, spot, 1.0, volatility));
                },
                name);
        }
    };
    const double none = std::numeric_limits<double>::quiet_NaN();
    refused({0.04, 0.0, 1.0, one}, 0.0, 0.2, "no spot");
    refused({0.04, 0.0, 1.0, one}, 1.0, none, "no volatility");
    refused({-0.01, 0.0, 1.0, one}, 1.0, 0.2, "a negative rate");
    refused({0.04, -0.01, 1.0, one}, 1.0, 0.2, "a negative borrow cost");
    refused({0.04, 0.0, 0.5, one}, 1.0, 0.2, "a dividend at expiry");
    refused({none, 0.0, 1.0, one}, 1.0, 0.2, "no rate");
}

}  // namespace

int main() {
    return run_tests({
        {"puts_of_the_promised_range_come_from_the_network",
         puts_of_the_promised_range_come_from_the_network},
        {"other_puts_count_less", other_puts_count_less},
        {"the_limits_are_those_of_the_plan", the_limits_are_those_of_the_plan},
        {"shares_have_exact_derivatives", shares_have_exact_derivatives},
        {"inside_the_range_nothing_is_mixed", inside_the_range_nothing_is_mixed},
        {"no_price_is_below_what_exercising_today_pays",
         no_price_is_below_what_exercising_today_pays},
        {"a_low_volatility_gets_a_finer_grid", a_low_volatility_gets_a_finer_grid},
        {"outside_the_range_the_pde_takes_over", outside_the_range_the_pde_takes_over},
        {"greeks_of_the_pde_are_close", greeks_of_the_pde_are_close},
        {"greeks_of_a_mix_are_derivatives", greeks_of_a_mix_are_derivatives},
        {"inputs_without_sense_are_refused", inputs_without_sense_are_refused},
    });
}
