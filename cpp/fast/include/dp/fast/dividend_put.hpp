#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "dp/finite_difference_pde.hpp"

// American puts on a stock that pays cash dividends, from the integral equations of the exercise
// boundary. This is the reference for task 10C, so it is made for accuracy, not for speed.
//
// The dividends cut the time to expiry into periods. In each of them, the value is the expected
// value at the end of the period, plus the interest earned by early exercise, less the borrow cost
// (Goettsche and Vellekoop, 2011). At the boundary, that sum equals the exercise value. The solver
// works back from expiry to today:
//
// 1. In each period, the boundary is a chain of polynomials in the log of the time. Newton steps
//    with exact derivatives find them, and a polynomial that is not accurate enough gets shorter.
// 2. The value right after the ex-date is stored as a polynomial in the log of the spot. The period
//    before it starts from there.
//
// Dividends follow docs/pde-numerical-contract.md: on the ex-date, the spot falls by the cash
// amount, but not below zero, and exercise just before it is allowed. If the spot may well fall to
// zero, exercise can also pay shortly before an ex-date, for very low spots.
namespace dp::fast {

// Everything about an option but its spot, in units of the strike. Between two ex-dates the stock
// has a constant volatility, rate, and yield. The yield stands for a borrow cost and is not
// negative. With a negative one, exercise would not pay below a second boundary.
struct DividendProblem {
    double rate;
    double yield;
    double volatility;
    double maturity;
    std::vector<dp::CashDividend> dividends;  // sorted, positive, and paid before expiry
};

struct DividendPutSettings {
    int boundary_nodes;  // of each polynomial of the boundary
    int value_nodes;     // of the value after an ex-date, at first; doubled until it is accurate
    int premium_points;  // for each part of the early-exercise integral
    double tolerance;    // between value and exercise value on the boundary, between the nodes
};
inline constexpr DividendPutSettings dividend_put_labels{12, 64, 16, 1e-10};
inline constexpr DividendPutSettings dividend_put_reference{16, 128, 32, 1e-11};

class DividendPut {
   public:
    // Throws if the problem is invalid. See `converged` for one that could not be solved.
    DividendPut(const DividendProblem& problem, const DividendPutSettings& settings);

    // In units of the strike. Theta is per year, for a date that moves on towards fixed ex-dates
    // and a fixed expiry.
    struct Values {
        double price;
        double delta;
        double gamma;
        double theta;
    };
    // For spots between `lowest_spot` and `highest_spot`.
    [[nodiscard]] Values at(double spot) const;
    static constexpr double lowest_spot = 0.4;
    static constexpr double highest_spot = 2.5;

    // Whether the put is exercised right now.
    [[nodiscard]] bool exercised(double spot) const;

    // Period 0 starts today, and the last one ends at expiry. This is the log of the exercise
    // boundary at a time `left` before the end of a period, or -infinity where no spot that
    // matters is exercised.
    [[nodiscard]] double log_boundary(std::size_t period, double left) const;

    // The largest difference between value and exercise value that was found on a boundary.
    [[nodiscard]] double mismatch() const;
    [[nodiscard]] bool converged() const { return mismatch() < 1e-7; }

    // Number of polynomials, for tests of the solver itself.
    [[nodiscard]] std::size_t size() const;

   private:
    struct Solution;
    std::shared_ptr<const Solution> solution_;
};

// In units of the strike. Vega is per unit of volatility, theta per year, and rho per unit of rate.
struct AllGreeks {
    double price;
    double delta;
    double gamma;
    double vega;
    double theta;
    double rho;
};

// The price and its Greeks at several spots. Vega and rho come from four more solutions, with a
// volatility and a rate that are a little higher or lower. Throws if one of them is not accurate.
//
// Theta and rho can jump at the boundary. When the next dividend is worth about as much as the
// interest until then, the choice between exercising now and waiting depends on the rate alone. So
// all Greeks of a spot belong to the choice that is made there.
[[nodiscard]] std::vector<AllGreeks> dividend_put_greeks(const DividendProblem& problem,
                                                         std::span<const double> spots,
                                                         const DividendPutSettings& settings);

}  // namespace dp::fast
