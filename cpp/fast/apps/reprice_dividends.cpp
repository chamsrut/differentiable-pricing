// Prices options on stocks with cash dividends once more with the methods of the labels, at a finer
// setting (task 10C). That shows how accurate the labels are.
//
//     dp_reprice_dividends METHOD GRID < options > results
//
// METHOD is the setting of the integral equations for puts: "labels" as in the dataset, "reference"
// as in gate 1, or "finest". Calls come from the PDE, with GRID intervals in the log of the spot
// and half as many time steps. With "pde" as the method, puts do as well.
//
// The input is that of dp_price_dividend_options. The output has six doubles for each option:
// price, delta, gamma, vega, theta, and rho, per unit, with theta per year. The PDE only gives the
// first two, and the others are not a number then. Runs on every core.

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "dividend_changes.hpp"
#include "dp/fast/dividend_put.hpp"
#include "parallel.hpp"
#include "problem_rows.hpp"
#include "rows.hpp"

namespace {

static_assert(dp::fast::portable, "link dp_fast_portable, or the labels differ from the dataset");

using dp::fast::AllGreeks;
using dp::fast::DividendProblem;
using dp::fast::DividendPutSettings;

constexpr std::size_t columns = 1U + problem_numbers + 1U;
constexpr std::size_t values = 6;
constexpr double nothing = std::numeric_limits<double>::quiet_NaN();

// Nothing for the PDE.
[[nodiscard]] std::optional<DividendPutSettings> settings_of(const std::string_view method) {
    if (method == "labels") {
        return dp::fast::dividend_put_labels;
    }
    if (method == "reference") {
        return dp::fast::dividend_put_reference;
    }
    if (method == "finest") {
        return DividendPutSettings{20, 256, 64, 1e-12};
    }
    if (method == "pde") {
        return std::nullopt;
    }
    throw std::runtime_error("the method must be labels, reference, finest, or pde");
}

// Options of the same type on the same stock that follow each other, because the solver gives all
// spots at once.
struct Group {
    std::size_t first;
    std::size_t count;
};
[[nodiscard]] std::vector<Group> groups_of(const std::vector<double>& input) {
    std::vector<Group> groups;
    for (std::size_t option = 0; option * columns < input.size(); ++option) {
        const std::span<const double> row(&input[option * columns], columns - 1U);
        if (!groups.empty() &&
            std::ranges::equal(row, std::span(&input[(option - 1U) * columns], columns - 1U))) {
            ++groups.back().count;
        } else {
            groups.push_back({option, 1U});
        }
    }
    return groups;
}

[[nodiscard]] std::vector<AllGreeks> price(const bool call, const DividendProblem& problem,
                                           const std::vector<double>& spots,
                                           const std::optional<DividendPutSettings>& puts,
                                           const int grid) {
    if (!call && puts) {
        return dividend_put_greeks(problem, spots, *puts);
    }
    std::vector<AllGreeks> results;
    for (const double spot : spots) {
        const auto type = call ? dp::OptionType::call : dp::OptionType::put;
        const dp::fast::PdeResult found = pde(type, problem, spot, grid);
        results.push_back({found.price, found.delta, nothing, nothing, nothing, nothing});
    }
    return results;
}

void run(const std::string_view method, const int grid) {
    const auto puts = settings_of(method);
    const std::vector<double> input = read_numbers();
    if (input.size() % columns != 0U) {
        throw std::runtime_error("the input ends in the middle of an option");
    }
    const std::vector<Group> groups = groups_of(input);
    std::vector<double> results(input.size() / columns * values);
    on_all_cores(groups.size(), [&](const std::size_t index) {
        const auto [first, count] = groups[index];
        const std::span<const double> row(&input[first * columns], columns);
        if (row[0] != 0.0 && row[0] != 1.0) {
            throw std::runtime_error("a type must be 0 for a put or 1 for a call");
        }
        std::vector<double> spots;
        for (std::size_t option = first; option < first + count; ++option) {
            spots.push_back(input[option * columns + columns - 1U]);
        }
        const auto found = price(row[0] == 1.0, problem_of(row.subspan(1)), spots, puts, grid);
        for (std::size_t option = 0; option < count; ++option) {
            const auto [price, delta, gamma, vega, theta, rho] = found[option];
            std::ranges::copy(std::array{price, delta, gamma, vega, theta, rho},
                              &results[(first + option) * values]);
        }
    });
    write_numbers(results);
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count != 3) {
        std::cerr << "usage: dp_reprice_dividends METHOD GRID < options > results\n";
        return 2;
    }
    try {
        run(arguments[1], std::stoi(arguments[2]));
    } catch (const std::exception& error) {
        std::cerr << "dp_reprice_dividends: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
