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

// The boundary at any point of the formula. `log_strike` is in units of the spot.
struct ExactBoundary {
    const dp::fast::DividendPut& solution;
    double log_strike;

    [[nodiscard]] dp::fast::Wide operator()(const dp::fast::WideBits period,
                                            const dp::fast::Wide left, const dp::fast::Wide) const {
        dp::fast::Wide result;
        for (std::size_t point = 0; point < dp::fast::wide; ++point) {
            const double time = std::max(static_cast<double>(left[point]), 1e-9);
            const double level =
                solution.log_boundary(static_cast<std::size_t>(period[point]), time);
            result[point] = static_cast<float>(std::max(level, lowest_log_boundary) + log_strike);
        }
        return result;
    }
};

// What a put is worth if nobody exercises it right now. The problem, the solution, and the spot are
// in units of the strike. The correction at today's boundary (see dividend_quote.hpp) is left out,
// because it would hide a part of the error.
[[nodiscard]] inline double price_with_exact_boundary(const dp::fast::DividendProblem& problem,
                                                      const dp::fast::DividendPut& solution,
                                                      const double spot) {
    const auto& dividends = problem.dividends;
    dp::fast::SinglePut<false> put({problem.rate, problem.yield, problem.maturity, dividends}, spot,
                                   1.0, problem.volatility);
    put.start();
    dp::fast::SingleCorrections<false> none{};
    none.gaps = put.start_gaps();
    put.finish(none);

    if (put.first() < dividends.size()) {
        // The boundary at both ends of each period decides where the points of the integrals lie.
        dp::fast::Wide after = put.curves().after;
        dp::fast::Wide risen = put.curves().risen;
        for (std::size_t i = 0; i < dividends.size(); ++i) {
            const double from = i > 0U ? dividends[i - 1U].ex_time : 0.0;
            const double to = dividends[i].ex_time;
            const double next =
                i + 1U < dividends.size() ? dividends[i + 1U].ex_time : problem.maturity;
            const double level = std::exp(solution.log_boundary(i + 1U, next - to));
            after[i] = static_cast<float>(level);
            const double beginning = solution.log_boundary(i, to - from);
            if (beginning > lowest_log_boundary) {
                risen[i] = static_cast<float>(beginning - std::log(level + dividends[i].amount));
            }
        }
        put.use(after, risen);
    }
    const ExactBoundary boundary{solution, -std::log(spot)};
    return spot * (put.european().value + static_cast<double>(put.premium(boundary)) +
                   static_cast<double>(put.near_zero()));
}
