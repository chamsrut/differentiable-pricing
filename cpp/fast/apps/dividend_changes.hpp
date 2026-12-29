#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "dividend_sampling.hpp"
#include "dp/fast/dividend_put.hpp"
#include "dp/fast/pde.hpp"

// Greeks from the PDE, which only gives a price and a delta (task 10C). The others are changes for
// shifted inputs.

// Half of the move of the spot for gamma in gate 1, relative to the spot.
inline constexpr double half_move = 0.005;

// The shifts of the volatility, relative to it, and of the rate.
inline constexpr double volatility_shift = 0.01;
inline constexpr double rate_shift = 1e-4;

[[nodiscard]] inline dp::fast::DividendProblem more_volatile(
    const dp::fast::DividendProblem& problem, const double shift) {
    dp::fast::DividendProblem shifted = problem;
    shifted.volatility += shift;
    return shifted;
}
[[nodiscard]] inline dp::fast::DividendProblem higher_rate(const dp::fast::DividendProblem& problem,
                                                           const double shift) {
    dp::fast::DividendProblem shifted = problem;
    shifted.rate += shift;
    return shifted;
}
// Time has moved on, and every date is closer.
[[nodiscard]] inline dp::fast::DividendProblem later(const dp::fast::DividendProblem& problem,
                                                     const double shift) {
    dp::fast::DividendProblem shifted = problem;
    shifted.maturity -= shift;
    for (dp::CashDividend& dividend : shifted.dividends) {
        dividend.ex_time -= shift;
    }
    return shifted;
}

// Vega, theta, and rho as changes of a price for a shifted input, divided by the shift. `price`
// gets the function that shifts the problem, and the shift.
template <class Price>
void set_changes(dp::fast::AllGreeks& greeks, const dp::fast::DividendProblem& problem,
                 const Price& price) {
    const auto change = [&](const auto shifted, const double shift) {
        return (price(shifted, shift) - price(shifted, -shift)) / (2.0 * shift);
    };
    greeks.vega = change(more_volatile, volatility_shift * problem.volatility);
    greeks.theta = change(later, std::min(0.25 / 365.0, 0.1 * first_date(problem)));
    greeks.rho = change(higher_rate, rate_shift);
}

// With `space` intervals in the log of the spot, and half as many steps in time.
[[nodiscard]] inline dp::fast::PdeResult pde(const dp::OptionType type,
                                             const dp::fast::DividendProblem& problem,
                                             const double spot, const int space) {
    return dp::fast::pde(
        {type, {spot, 1.0, problem.maturity, problem.rate, problem.yield, problem.volatility}},
        {space, space / 2}, problem.dividends);
}

// For gate 1. In place of gamma, `greeks` holds the change of delta for a move of the spot by 1%.
struct PdeChanges {
    dp::fast::AllGreeks greeks;
    int mixed_steps;  // of all solutions together, see PdeResult
};
[[nodiscard]] inline PdeChanges pde_changes(const dp::OptionType type,
                                            const dp::fast::DividendProblem& problem,
                                            const double spot, const int space) {
    PdeChanges changes{};
    const auto solve = [&](const dp::fast::DividendProblem& shifted, const double at) {
        const dp::fast::PdeResult result = pde(type, shifted, at, space);
        changes.mixed_steps += result.mixed_steps;
        return result;
    };
    const dp::fast::PdeResult here = solve(problem, spot);
    changes.greeks.price = here.price;
    changes.greeks.delta = here.delta;
    changes.greeks.gamma = solve(problem, (1.0 + half_move) * spot).delta -
                           solve(problem, (1.0 - half_move) * spot).delta;
    set_changes(changes.greeks, problem, [&](const auto shifted, const double shift) {
        return solve(shifted(problem, shift), spot).price;
    });
    return changes;
}

// The labels of a call. Gamma comes from the delta at four spots close by, compared with how far
// the spot spreads until the next date. Theta comes from the Black-Scholes equation.
//
// The direct solve needs a single boundary between holding and exercising. Far in the money, both
// can be worth the same up to rounding, and then it finds many. That does no harm if a coarser grid
// gives the same price. Throws std::runtime_error if it does not.
[[nodiscard]] inline dp::fast::AllGreeks call_greeks(const dp::fast::DividendProblem& problem,
                                                     const double spot, const int space) {
    bool mixed = false;
    const auto solve = [&](const dp::fast::DividendProblem& shifted, const double at) {
        const dp::fast::PdeResult result = pde(dp::OptionType::call, shifted, at, space);
        mixed = mixed || result.mixed_steps > 0;
        return result;
    };
    const auto change = [&](const auto shifted, const double shift) {
        return (solve(shifted(problem, shift), spot).price -
                solve(shifted(problem, -shift), spot).price) /
               (2.0 * shift);
    };
    const dp::fast::PdeResult here = solve(problem, spot);
    dp::fast::AllGreeks greeks{};
    greeks.price = here.price;
    greeks.delta = here.delta;
    greeks.vega = change(more_volatile, volatility_shift * problem.volatility);
    greeks.rho = change(higher_rate, rate_shift);
    if (here.price - (spot - 1.0) > 1e-9) {  // otherwise it is exercised right now
        const double move = 0.1 * problem.volatility * dp::fast::square_root(first_date(problem));
        const auto slope = [&](const double by) {
            return (solve(problem, spot * (1.0 + by)).delta -
                    solve(problem, spot * (1.0 - by)).delta) /
                   (2.0 * by * spot);
        };
        greeks.gamma = (4.0 * slope(move) - slope(2.0 * move)) / 3.0;
        const double spread = problem.volatility * spot;
        greeks.theta = problem.rate * here.price -
                       (problem.rate - problem.yield) * spot * here.delta -
                       0.5 * spread * spread * greeks.gamma;
    }
    if (mixed) {
        const dp::fast::PdeResult coarser = pde(dp::OptionType::call, problem, spot, space / 2);
        if (std::abs(here.price - coarser.price) > 1e-7 * spot ||
            std::abs(here.delta - coarser.delta) > 1e-5) {
            throw std::runtime_error("the direct solve of the PDE does not hold");
        }
    }
    return greeks;
}
