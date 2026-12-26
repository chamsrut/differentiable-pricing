#include "dp/fast/trees.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "dp/fast/math.hpp"
#include "validate.hpp"

namespace dp::fast {
namespace {

// Relative change of volatility behind a tree's vega, multiplied by the square root of the number
// of steps. The price error of a tree varies with volatility, and a smaller change would magnify
// that variation. This one was close to the best at every depth tried, from 16 to 4,096 steps.
constexpr double volatility_step = 0.5;

struct PriceAndDelta {
    double price;
    double delta;
};

// Black-Scholes prices of a call (sign = +1) or put (sign = -1) at several spots.
[[nodiscard]] Vd european(const Vd spot, const double sign, const double log_growth,
                          const double deviation, const double growth_discount,
                          const double strike_discount, const Vd log_moneyness) {
    const Vd d1 = (log_moneyness + log_growth) / deviation + 0.5 * deviation;
    const Vd first = normal(d1 * sign).cdf;
    const Vd second = normal((d1 - deviation) * sign).cdf;
    return (spot * growth_discount * first - strike_discount * second) * sign;
}

[[nodiscard]] PriceAndDelta solve(const Contract& contract, const int steps, const bool smoothed) {
    validate(contract);
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    if (steps < 2) {
        throw std::invalid_argument("a tree needs at least two steps");
    }
    const double sign = contract.type == dp::OptionType::call ? 1.0 : -1.0;
    const double step = maturity / steps;
    const double log_up = volatility * square_root(step);
    const double up = exponential(log_up);
    const double down = exponential(-log_up);
    const double probability = (exponential((rate - yield) * step) - down) / (up - down);
    if (!(probability > 0.0 && probability < 1.0)) {
        throw std::invalid_argument("the tree needs more steps: a probability is outside (0, 1)");
    }
    const double discount = exponential(-rate * step);
    const double weight_up = discount * probability;
    const double weight_down = discount * (1.0 - probability);

    // Node j of level n has spot S * u^(2j - n). `band` is the largest |2j - n| visited.
    const double drift = std::abs(rate - yield - 0.5 * volatility * volatility) * maturity;
    const int band = static_cast<int>(8.0 * std::sqrt(static_cast<double>(steps)) + drift / log_up);
    const auto first_node = [&](const int level) { return std::max(0, (level - band) / 2); };
    const auto last_node = [&](const int level) { return std::min(level, (level + band) / 2); };

    // Exercise values depend only on 2j - n, so two arrays serve every level: even[j] belongs to
    // spot S * u^(2j - N) and odd[j] to S * u^(2j - N + 1). A vector may run past the last node of
    // a level, so every array is filled a little further than the band.
    const std::size_t size = static_cast<std::size_t>(steps) + 4U * lanes;
    thread_local AlignedDoubles storage;
    storage.resize(3U * size);
    double* const values = storage.data();
    double* const even = values + size;
    double* const odd = even + size;
    Vd offset;
    for (int lane = 0; lane < lanes; ++lane) {
        offset[lane] = 2.0 * lane;
    }
    const auto log_ratios = [&](const int lowest) {
        return (offset + static_cast<double>(lowest)) * log_up;
    };
    const auto exercise = [&](const int lowest) {
        return maximum((exponential(log_ratios(lowest)) * spot - strike) * sign, Vd{});
    };
    const int first = first_node(steps);
    const int end = last_node(steps) + lanes + 1;
    for (int j = std::max(0, first - 1); j <= end; j += lanes) {
        store(even + j, exercise(2 * j - steps));
        store(odd + j, exercise(2 * j - steps + 1));
    }

    // Nodes that enter the band later start from the exercise value at a spot of zero.
    std::fill(values, values + first, sign < 0.0 ? strike : 0.0);
    int level = steps;
    if (smoothed) {
        --level;
        const double log_moneyness = logarithm(spot / strike);
        const double growth_discount = exponential(-yield * step);
        for (int j = first_node(level); j <= end; j += lanes) {
            const Vd log_ratio = log_ratios(2 * j - level);
            const Vd price =
                european(exponential(log_ratio) * spot, sign, (rate - yield) * step, log_up,
                         growth_discount, strike * discount, log_ratio + log_moneyness);
            store(values + j, maximum(price, load(odd + j)));
        }
    } else {
        for (int j = first; j <= end; j += lanes) {
            store(values + j, load(even + j));
        }
    }

    double delta = 0.0;
    while (level > 0) {
        --level;
        const int back = steps - level;
        const double* const payoff = (back % 2 == 0 ? even : odd) + back / 2;
        const int high = last_node(level);
        for (int j = first_node(level); j <= high; j += lanes) {
            const Vd hold = load(values + j) * weight_down + load(values + j + 1) * weight_up;
            store(values + j, maximum(hold, load(payoff + j)));
        }
        if (level == 1) {
            delta = (values[1] - values[0]) / (spot * (up - down));
        }
    }
    return {values[0], delta};
}

template <class Price>
[[nodiscard]] Greeks with_vega(const Contract& contract, const int steps,
                               const PriceAndDelta centre, Price price) {
    const double step = volatility_step / std::sqrt(steps) * contract.input.volatility;
    Contract up = contract;
    Contract down = contract;
    up.input.volatility += step;
    down.input.volatility -= step;
    return {centre.price, centre.delta, (price(up) - price(down)) / (2.0 * step)};
}

}  // namespace

double crr_tree(const Contract& contract, const int steps) {
    return solve(contract, steps, false).price;
}

double averaged_tree(const Contract& contract, const int steps) {
    return 0.5 * (crr_tree(contract, steps) + crr_tree(contract, steps + 1));
}

Greeks averaged_tree_greeks(const Contract& contract, const int steps) {
    const PriceAndDelta even = solve(contract, steps, false);
    const PriceAndDelta odd = solve(contract, steps + 1, false);
    const PriceAndDelta centre{0.5 * (even.price + odd.price), 0.5 * (even.delta + odd.delta)};
    return with_vega(contract, steps, centre,
                     [&](const Contract& moved) { return averaged_tree(moved, steps); });
}

double smoothed_tree(const Contract& contract, const int steps) {
    return solve(contract, steps, true).price;
}

double extrapolated_tree(const Contract& contract, const int steps) {
    return 2.0 * smoothed_tree(contract, steps) - smoothed_tree(contract, steps / 2);
}

Greeks extrapolated_tree_greeks(const Contract& contract, const int steps) {
    const PriceAndDelta fine = solve(contract, steps, true);
    const PriceAndDelta coarse = solve(contract, steps / 2, true);
    const PriceAndDelta centre{2.0 * fine.price - coarse.price, 2.0 * fine.delta - coarse.delta};
    return with_vega(contract, steps, centre,
                     [&](const Contract& moved) { return extrapolated_tree(moved, steps); });
}

}  // namespace dp::fast
