// Prices puts on stocks with cash dividends with a trained network, on one core (task 10C).
//
//     dp_price_dividends MODEL [price-only] < puts > results
//
// MODEL is a folder that dividend_model.hpp describes. The input has 34 doubles for each put: rate,
// yield, volatility, maturity, number of dividends, room for 14 ex-dates, room for 14 amounts, and
// the spot. The strike is 1. The output has seven doubles for each put: price, delta, gamma, vega,
// theta, rho, and the log of today's boundary. Below it, the put is exercised, unless waiting for
// the first ex-date is worth more. It is NaN if exercise never pays today or if the network does
// not find a boundary. The Greeks are per unit, and theta is per year. With price-only, they are
// missing, which saves most of the time.

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "../src/dividend_model.hpp"
#include "../src/dividend_plain_network.hpp"
#include "../src/dividend_pricer.hpp"
#include "dp/fast/math.hpp"
#include "problem_rows.hpp"
#include "rows.hpp"

namespace {

template <bool greeks, class Pricer>
void add_result(const Pricer& pricer, const std::span<const double> row,
                std::vector<double>& results) {
    const dp::fast::DividendProblem problem = problem_of(row);
    const dp::fast::ExpiryTerms terms{problem.rate, problem.yield, problem.maturity,
                                      problem.dividends};
    const double spot = row.back();
    if constexpr (greeks) {
        dp::fast::AllGreeks all{};
        double boundary = std::numeric_limits<double>::quiet_NaN();
        if constexpr (std::is_same_v<Pricer, dp::fast::DividendPricer>) {
            const auto put = pricer.template put<true>(terms, spot, 1.0, problem.volatility);
            all = put.quote();
            if (put.exercise_pays()) {
                boundary = std::log(spot) + dp::fast::jet::value(put.boundary_today());
            }
        } else {
            all = pricer.template quote<true>(terms, spot, 1.0, problem.volatility);
        }
        const auto [price, delta, gamma, vega, theta, rho] = all;
        results.insert(results.end(), {price, delta, gamma, vega, theta, rho, boundary});
    } else {
        results.push_back(pricer.template quote<false>(terms, spot, 1.0, problem.volatility));
    }
}

template <class Pricer>
void price_all(const Pricer& pricer, const bool with_greeks) {
    const std::vector<double> input = read_numbers();
    constexpr std::size_t columns = problem_numbers + 1U;
    if (input.size() % columns != 0U) {
        throw std::runtime_error("the input ends in the middle of a put");
    }
    std::vector<double> results;
    for (std::size_t start = 0; start < input.size(); start += columns) {
        const std::span<const double> row(&input[start], columns);
        with_greeks ? add_result<true>(pricer, row, results)
                    : add_result<false>(pricer, row, results);
    }
    write_numbers(results);
}

void run(const std::string& folder, const bool with_greeks) {
    const dp::fast::FlushDenormals flush;
    const dp::fast::DividendModel model = dp::fast::read_dividend_model(folder);
    if (model.form == "value_of_early_exercise") {
        price_all(dp::fast::PlainDividendPricer(model), with_greeks);
    } else {
        price_all(dp::fast::DividendPricer(model), with_greeks);
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const bool price_only = count == 3 && std::string(arguments[2]) == "price-only";
    if (count != 2 && !price_only) {
        std::cerr << "usage: dp_price_dividends MODEL [price-only] < puts > results\n";
        return 2;
    }
    try {
        run(arguments[1], !price_only);
    } catch (const std::exception& error) {
        std::cerr << "dp_price_dividends: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
