#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "../src/dividend_single.hpp"
#include "dp/fast/dividend_put.hpp"

// The formula of the pricer for cash dividends, with the exact exercise boundary in place of what a
// network finds. That leaves only the error of the formula itself (gate 2 of task 10C).

// Where the solver finds no boundary, nobody exercises at a spot above this one, by its log.
inline constexpr double lowest_log_boundary = -9.0;

// The boundary at any point of the formula. `log_strike` is in units of the spot. The put begins
// with the period `first` of the solution.
struct ExactBoundary {
    const dp::fast::DividendPut& solution;
    double log_strike;
    double move = 0.0;  // of the log of the whole boundary
    std::size_t first = 0;

    // For the put right after the first ex-date.
    [[nodiscard]] ExactBoundary after_first(const double log_strike_) const {
        return {solution, log_strike_, move, first + 1U};
    }

    [[nodiscard]] dp::fast::Wide operator()(const dp::fast::WideBits period,
                                            const dp::fast::Wide left, const dp::fast::Wide) const {
        dp::fast::Wide result;
        for (std::size_t point = 0; point < dp::fast::wide; ++point) {
            const double time = std::max(static_cast<double>(left[point]), 1e-9);
            const double level =
                solution.log_boundary(first + static_cast<std::size_t>(period[point]), time);
            result[point] =
                static_cast<float>(std::max(level, lowest_log_boundary) + move + log_strike);
        }
        return result;
    }
};

// A put after the pricer got the exact boundary at the beginning and the end of each period. The
// problem, the solution, and the spot are in units of the strike. The problem has to stay in
// memory. A test can move the log of the whole boundary by `move`, like a network that is a little
// wrong.
[[nodiscard]] inline dp::fast::SinglePut<false> with_exact_boundary(
    const dp::fast::DividendProblem& problem, const dp::fast::DividendPut& solution,
    const double spot, const double move = 0.0) {
    const auto& dividends = problem.dividends;
    dp::fast::SinglePut<false> put({problem.rate, problem.yield, problem.maturity, dividends}, spot,
                                   1.0, problem.volatility);
    put.start();
    dp::fast::SingleCorrections<false> exact{};
    for (std::size_t j = 0; j < dp::fast::wide; ++j) {
        const double root = dp::fast::last_points.root[j];
        const double level = solution.log_boundary(
            dividends.size(), root * root * static_cast<double>(put.dates().life));
        exact.gaps[j] = static_cast<float>(-(level + move) / problem.volatility);
    }
    put.finish(exact);

    if (put.first() < dividends.size()) {
        // The boundary at both ends of each period decides where the points of the integrals lie.
        dp::fast::Wide after = put.curves().after;
        dp::fast::Wide risen = put.curves().risen;
        for (std::size_t i = 0; i < dividends.size(); ++i) {
            const double from = i > 0U ? dividends[i - 1U].ex_time : 0.0;
            const double to = dividends[i].ex_time;
            const double next =
                i + 1U < dividends.size() ? dividends[i + 1U].ex_time : problem.maturity;
            const double level = std::exp(solution.log_boundary(i + 1U, next - to) + move);
            after[i] = static_cast<float>(level);
            const double beginning = solution.log_boundary(i, to - from);
            if (beginning > lowest_log_boundary) {
                risen[i] =
                    static_cast<float>(beginning + move - std::log(level + dividends[i].amount));
            }
        }
        put.use(after, risen);
    }
    return put;
}

// What the put is worth if nobody exercises it right now. The scale at today's boundary (see
// dividend_quote.hpp) is left out, because it would hide a part of the error.
[[nodiscard]] inline double price_with_exact_boundary(const dp::fast::DividendProblem& problem,
                                                      const dp::fast::DividendPut& solution,
                                                      const double spot, const double move = 0.0) {
    const auto put = with_exact_boundary(problem, solution, spot, move);
    return spot * put.held(ExactBoundary{solution, -std::log(spot), move}).value;
}
