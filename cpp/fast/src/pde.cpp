#include "dp/fast/pde.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "dp/fast/math.hpp"
#include "validate.hpp"

namespace dp::fast {
namespace {

// Standard deviations between the spot and the edges of the grid. The chance of reaching an edge is
// below 1e-6, and the value set there is itself nearly exact.
constexpr double band = 5.0;

// Relative change of volatility behind the vega. Prices carry a small error that depends on where
// the exercise boundary falls between two nodes, and a smaller change would magnify it. This one
// was close to the best at every size tried, from 50 to 3,200 intervals.
[[nodiscard]] double volatility_step(const int intervals) {
    return std::max(6.0 / intervals, 0.005);
}

constexpr int smallest_segment = 4;  // time steps between two dividends

// Beyond this many intervals, the volatility is too low for this method.
constexpr double most_intervals = 1e6;

// Nodes run from the edge where the option is worthless to the edge where it is exercised: upwards
// in spot for a call (step > 0) and downwards for a put (step < 0).
struct Grid {
    double worthless_edge;  // log-spot of node 0
    double step;
    std::size_t intervals;
};

[[nodiscard]] double sign_of(const Contract& contract) {
    return contract.type == dp::OptionType::call ? 1.0 : -1.0;
}

[[nodiscard]] Grid make_grid(const Contract& contract, const int space,
                             const std::span<const dp::CashDividend> dividends) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    const double variance = volatility * volatility;
    const double drift = std::abs(rate - yield - 0.5 * variance);
    double paid = 0.0;
    for (const dp::CashDividend& dividend : dividends) {
        paid += dividend.amount;
    }
    const double fall = -logarithm(std::max(1.0 - paid / spot, 0.05));
    const double half = band * volatility * square_root(maturity) + drift * maturity + fall;

    // Central differences need drift * |step| <= variance, or prices can oscillate.
    const double intervals = std::max(static_cast<double>(space), 2.0 * half * drift / variance);
    if (!(intervals < most_intervals)) {
        throw std::invalid_argument("the volatility is too low for the PDE");
    }
    const auto count = static_cast<std::size_t>(std::ceil(intervals));
    const double step = sign_of(contract) * 2.0 * half / static_cast<double>(count);

    // Shift the grid by at most half a step, so that the bend of the payoff falls on a node.
    const double edge = logarithm(spot) - sign_of(contract) * half;
    const double position = (logarithm(strike) - edge) / step;
    return {edge + (position - std::round(position)) * step, step, count};
}

class Solver {
   public:
    Solver(const Contract& contract, const Grid& grid)
        : grid_(grid),
          sign_(sign_of(contract)),
          rate_(contract.input.rate),
          yield_(contract.input.dividend_yield),
          spots_(grid.intervals + 1U),
          payoff_(spots_.size()),
          values_(spots_.size()),
          next_(spots_.size()),
          inverse_(spots_.size()),
          slopes_(spots_.size()) {
        const double variance = contract.input.volatility * contract.input.volatility;
        const double drift = rate_ - yield_ - 0.5 * variance;
        const double diffusion = 0.5 * variance / (grid.step * grid.step);
        inner_ = diffusion - 0.5 * drift / grid.step;
        outer_ = diffusion + 0.5 * drift / grid.step;
        for (std::size_t node = 0; node < spots_.size(); ++node) {
            spots_[node] = exponential(grid.worthless_edge + static_cast<double>(node) * grid.step);
            payoff_[node] = std::max(sign_ * (spots_[node] - contract.input.strike), 0.0);
        }
        values_ = payoff_;
    }

    // Moves back in time by `length`. The first steps are short, because the exercise boundary
    // moves fastest there, and each of the first two is replaced by two implicit half steps, which
    // damp the bend in the starting values.
    void advance(const double length, const int steps) {
        double done = 0.0;
        for (int index = 1; index <= steps; ++index) {
            const double fraction = static_cast<double>(index) / steps;
            const double target = length * fraction * fraction;
            const double step = target - done;
            if (index <= 2) {
                take(0.5 * step, 1.0);
                take(0.5 * step, 1.0);
            } else {
                take(step, 0.5);
            }
            done = target;
        }
    }

    // Turns values just after an ex-date into values just before it.
    void pay(const double amount) {
        find_slopes();
        const double lowest = std::min(spots_.front(), spots_.back());
        for (std::size_t node = 0; node < spots_.size(); ++node) {
            const double after = spots_[node] - amount;
            double held = 0.0;
            if (after > lowest) {
                held = interpolate(logarithm(after)).value;
            } else if (sign_ < 0.0) {
                held = values_.back() + lowest - std::max(after, 0.0);
            }
            next_[node] = std::max(held, payoff_[node]);
        }
        values_.swap(next_);
    }

    [[nodiscard]] PdeResult result(const double spot) {
        find_slopes();
        const auto [value, slope] = interpolate(logarithm(spot));
        return {value, slope / spot, mixed_steps_};
    }

   private:
    struct ValueAndSlope {
        double value;
        double slope;  // in log-spot
    };

    // One time step: implicit for `weight` = 1 and Crank-Nicolson for `weight` = 0.5.
    void take(const double step, const double weight) {
        const std::size_t last = grid_.intervals;
        const double centre = -(inner_ + outer_ + rate_);
        const double known = (1.0 - weight) * step;
        const double known_inner = known * inner_;
        const double known_centre = 1.0 + known * centre;
        const double known_outer = known * outer_;
        const double* const __restrict old = values_.data();
        const double* const __restrict payoff = payoff_.data();
        double* const __restrict pivot = inverse_.data();
        double* const __restrict next = next_.data();
        for (std::size_t node = 1; node < last; ++node) {
            next[node] = known_inner * old[node - 1U] + known_centre * old[node] +
                         known_outer * old[node + 1U];
        }

        // Deep in the money the option is the stock against an amount of cash.
        const double cash = spots_[last] - sign_ * values_[last];
        const double held = sign_ * (spots_[last] * exponential(-yield_ * step) -
                                     cash * exponential(-rate_ * step));
        next[0] = 0.0;
        next[last] = std::max(held, payoff[last]);

        // Eliminate towards the exercise region, then substitute back out of it. Each node is
        // compared with its exercise value when its neighbour on that side is already final. The
        // pivots do not depend on the values, and settle to a constant after a few nodes.
        const double inner = -weight * step * inner_;
        const double outer = -weight * step * outer_;
        const double diagonal = 1.0 - weight * step * centre;
        double inverse = 1.0 / diagonal;
        for (std::size_t node = 1; node < last; ++node) {
            pivot[node] = inverse;
            const double following = 1.0 / (diagonal - inner * outer * inverse);
            if (std::abs(following - inverse) <= 1e-16 * inverse) {
                std::fill(pivot + node + 1U, pivot + last, inverse);
                break;
            }
            inverse = following;
        }
        double neighbour = next[1];
        for (std::size_t node = 2; node < last; ++node) {
            neighbour = next[node] - inner * pivot[node - 1U] * neighbour;
            next[node] = neighbour;
        }
        for (std::size_t node = 1; node < last; ++node) {
            next[node] *= pivot[node];
            pivot[node] *= outer;
        }
        neighbour = next[last];
        for (std::size_t node = last - 1U; node > 0U; --node) {
            neighbour = std::max(next[node] - pivot[node] * neighbour, payoff[node]);
            next[node] = neighbour;
        }
        values_.swap(next_);
        check_regions();
    }

    // Counts this step if held and exercised nodes are not two separate blocks.
    void check_regions() {
        int changes = 0;
        for (std::size_t node = 1; node < grid_.intervals; ++node) {
            const bool here = (payoff_[node] > 0.0) & (values_[node] == payoff_[node]);
            const bool before =
                (payoff_[node - 1U] > 0.0) & (values_[node - 1U] == payoff_[node - 1U]);
            changes += here != before ? 1 : 0;
        }
        mixed_steps_ += changes > 1 ? 1 : 0;
    }

    // Fritsch-Carlson slopes per node, as in the project's PDE engine. The limits keep the cubic
    // from overshooting near the strike.
    void find_slopes() {
        const std::size_t last = grid_.intervals;
        for (std::size_t node = 1; node < last; ++node) {
            slopes_[node] = 0.5 * (values_[node + 1U] - values_[node - 1U]);
        }
        slopes_[0] = values_[1] - values_[0];
        slopes_[last] = values_[last] - values_[last - 1U];
        for (std::size_t node = 0; node < last; ++node) {
            const double secant = values_[node + 1U] - values_[node];
            if (secant == 0.0) {
                slopes_[node] = 0.0;
                slopes_[node + 1U] = 0.0;
                continue;
            }
            const double left = std::max(slopes_[node] / secant, 0.0);
            const double right = std::max(slopes_[node + 1U] / secant, 0.0);
            const double size = left * left + right * right;
            const double scale = size > 9.0 ? 3.0 / square_root(size) : 1.0;
            slopes_[node] = scale * left * secant;
            slopes_[node + 1U] = scale * right * secant;
        }
    }

    [[nodiscard]] ValueAndSlope interpolate(const double log_spot) const {
        const double position = (log_spot - grid_.worthless_edge) / grid_.step;
        const double cell =
            std::clamp(std::floor(position), 0.0, static_cast<double>(grid_.intervals - 1U));
        const auto node = static_cast<std::size_t>(cell);
        const double t = position - cell;
        const double secant = values_[node + 1U] - values_[node];
        const double first = slopes_[node];
        const double second = 3.0 * secant - 2.0 * first - slopes_[node + 1U];
        const double third = first + slopes_[node + 1U] - 2.0 * secant;
        return {values_[node] + t * (first + t * (second + t * third)),
                (first + t * (2.0 * second + t * 3.0 * third)) / grid_.step};
    }

    Grid grid_;
    double sign_;
    double rate_;
    double yield_;
    double inner_{};  // weight of the neighbour nearer the worthless edge
    double outer_{};  // and of the one nearer the exercise region
    int mixed_steps_{};
    std::vector<double> spots_;
    std::vector<double> payoff_;
    std::vector<double> values_;
    std::vector<double> next_;
    std::vector<double> inverse_;
    std::vector<double> slopes_;
};

[[nodiscard]] PdeResult solve(const Contract& contract, const Grid& grid, const int steps,
                              const std::span<const dp::CashDividend> dividends) {
    Solver solver(contract, grid);
    const double maturity = contract.input.maturity;
    double time = maturity;
    const auto advance_to = [&](const double target) {
        const double length = time - target;
        solver.advance(length, std::max(smallest_segment,
                                        static_cast<int>(std::ceil(steps * length / maturity))));
        time = target;
    };
    for (std::size_t index = dividends.size(); index-- > 0U;) {
        advance_to(dividends[index].ex_time);
        solver.pay(dividends[index].amount);
    }
    advance_to(0.0);
    return solver.result(contract.input.spot);
}

// The requested grid and one with half as many intervals and steps. They are chosen once per
// contract, so that all volatilities behind a vega share them and their error cancels.
class TwoGrids {
   public:
    TwoGrids(const Contract& contract, const PdeSettings& settings,
             const std::span<const dp::CashDividend> dividends)
        : fine_(make_grid(contract, settings.space, dividends)),
          coarse_(make_grid(contract, settings.space / 2, dividends)),
          steps_(settings.time),
          dividends_(dividends) {}

    [[nodiscard]] PdeResult solve(const Contract& contract) const {
        const PdeResult fine = fast::solve(contract, fine_, steps_, dividends_);
        const PdeResult coarse = fast::solve(contract, coarse_, steps_ / 2, dividends_);
        return {(4.0 * fine.price - coarse.price) / 3.0, (4.0 * fine.delta - coarse.delta) / 3.0,
                fine.mixed_steps + coarse.mixed_steps};
    }

   private:
    Grid fine_;
    Grid coarse_;
    int steps_;
    std::span<const dp::CashDividend> dividends_;
};

void validate(const Contract& contract, const PdeSettings& settings,
              const std::span<const dp::CashDividend> dividends) {
    validate(contract);
    if (settings.space < 16 || settings.time < 8) {
        throw std::invalid_argument("the PDE needs at least 16 intervals and 8 time steps");
    }
    double previous = 0.0;
    for (const dp::CashDividend& dividend : dividends) {
        if (!(dividend.amount > 0.0 && dividend.ex_time > previous &&
              dividend.ex_time < contract.input.maturity)) {
            throw std::invalid_argument(
                "dividends must be positive, sorted, and paid before expiry");
        }
        previous = dividend.ex_time;
    }
}

}  // namespace

PdeResult pde(const Contract& contract, const PdeSettings& settings,
              const std::span<const dp::CashDividend> dividends) {
    validate(contract, settings, dividends);
    return TwoGrids(contract, settings, dividends).solve(contract);
}

Greeks pde_greeks(const Contract& contract, const PdeSettings& settings,
                  const std::span<const dp::CashDividend> dividends) {
    validate(contract, settings, dividends);
    const TwoGrids grids(contract, settings, dividends);
    const double step = volatility_step(settings.space) * contract.input.volatility;
    Contract up = contract;
    Contract down = contract;
    up.input.volatility += step;
    down.input.volatility -= step;
    const PdeResult centre = grids.solve(contract);
    const double vega = (grids.solve(up).price - grids.solve(down).price) / (2.0 * step);
    return {centre.price, centre.delta, vega};
}

}  // namespace dp::fast
