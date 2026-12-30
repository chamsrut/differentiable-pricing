// Prices puts and calls on stocks with cash dividends as task 10C promises them: with a trained
// network, with the steps from ex-date to ex-date, and with the PDE outside their range.
//
//     dp_price_dividend_options MODEL [price-only] < options > results
//
// MODEL is a folder that dividend_model.hpp describes. The input has 35 doubles for each option:
// type (0 for a put, 1 for a call), rate, yield, volatility, maturity, number of dividends, room
// for 14 ex-dates, room for 14 amounts, and the spot. The strike is 1. The output has seven doubles
// for each option: price, delta, gamma, vega, theta, rho, and how much the fast pricer counts,
// from 0 to 1. The PDE has the rest. The Greeks are per unit, and theta is per year. With
// price-only, they are missing, so there are two doubles for each option. Runs on every core.

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/dividend_model.hpp"
#include "../src/dividend_option.hpp"
#include "dp/fast/math.hpp"
#include "parallel.hpp"
#include "problem_rows.hpp"
#include "rows.hpp"

namespace {

template <bool greeks>
void price_all(const dp::fast::DividendOptionPricer& pricer) {
    constexpr std::size_t columns = 1U + problem_numbers + 1U;
    constexpr std::size_t numbers = greeks ? 7U : 2U;
    const std::vector<double> input = read_numbers();
    if (input.size() % columns != 0U) {
        throw std::runtime_error("the input ends in the middle of an option");
    }
    std::vector<double> results(input.size() / columns * numbers);
    on_all_cores(input.size() / columns, [&](const std::size_t index) {
        const std::span<const double> row(&input[index * columns], columns);
        if (row[0] != 0.0 && row[0] != 1.0) {
            throw std::runtime_error("a type must be 0 for a put or 1 for a call");
        }
        const auto type = row[0] == 0.0 ? dp::OptionType::put : dp::OptionType::call;
        const dp::fast::DividendProblem problem = problem_of(row.subspan(1));
        const dp::fast::ExpiryTerms terms{problem.rate, problem.yield, problem.maturity,
                                          problem.dividends};
        const auto found = pricer.quote<greeks>(type, terms, row.back(), 1.0, problem.volatility);
        const std::span<double> result(&results[index * numbers], numbers);
        if constexpr (greeks) {
            const auto [price, delta, gamma, vega, theta, rho] = found.quote;
            std::ranges::copy(std::array{price, delta, gamma, vega, theta, rho}, result.begin());
        } else {
            result.front() = found.quote;
        }
        result.back() = found.share;
    });
    write_numbers(results);
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const bool price_only = count == 3 && std::string(arguments[2]) == "price-only";
    if (count != 2 && !price_only) {
        std::cerr << "usage: dp_price_dividend_options MODEL [price-only] < options > results\n";
        return 2;
    }
    try {
        const dp::fast::FlushDenormals flush;
        const dp::fast::DividendOptionPricer pricer(dp::fast::read_dividend_model(arguments[1]));
        price_only ? price_all<false>(pricer) : price_all<true>(pricer);
    } catch (const std::exception& error) {
        std::cerr << "dp_price_dividend_options: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
