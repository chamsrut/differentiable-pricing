#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>

#include "../src/dividend_dates.hpp"
#include "dp/fast/dividend_put.hpp"

// A problem as doubles, as in the dataset of task 10C: rate, yield, volatility, maturity, number of
// dividends, room for the ex-dates, and room for the amounts. Everything is in units of the strike.
inline constexpr std::size_t problem_numbers = 5U + 2U * dp::fast::most_dividends;

// The problem in the first numbers of a row.
[[nodiscard]] inline dp::fast::DividendProblem problem_of(const std::span<const double> row) {
    constexpr std::size_t most = dp::fast::most_dividends;
    const bool possible = row[4] >= 0.0 && row[4] <= static_cast<double>(most);  // and a number
    const std::size_t count = possible ? static_cast<std::size_t>(row[4]) : 0U;
    if (!possible || static_cast<double>(count) != row[4]) {
        throw std::runtime_error("a problem has an impossible number of dividends");
    }
    dp::fast::DividendProblem problem{row[0], row[1], row[2], row[3], {}};
    for (std::size_t index = 0; index < count; ++index) {
        problem.dividends.push_back({row[5U + index], row[5U + most + index]});
    }
    return problem;
}
