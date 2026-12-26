#pragma once

#include <algorithm>
#include <array>
#include <span>

#include "unit_put.hpp"

namespace dp::fast {

// European prices of puts with a strike of one.
template <class V>
[[nodiscard]] V european(const V log_spot, const V spot, const V maturity, const V rate,
                         const V yield, const V volatility) {
    const V deviation = volatility * square_root(maturity);
    const V d1 = (log_spot + (rate - yield) * maturity) / deviation + 0.5 * deviation;
    return exponential(V{} - rate * maturity) * normal(deviation - d1).cdf -
           spot * exponential(V{} - yield * maturity) * normal(V{} - d1).cdf;
}

// Prices puts with a strike of one, a vector at a time. `early` is called only when at least one
// of them may be exercised early. Its last argument says which ones, and the rates of the others
// are replaced by harmless ones. Whatever it returns, the price is at least the European one and
// the exercise value.
template <class Early>
void price_batch(const std::span<const Contract> contracts, double* const prices,
                 const Early early) {
    const auto run = [&]<class V>(const std::size_t first, V) {
        constexpr std::size_t size = static_cast<std::size_t>(width<V>);
        std::array<std::array<double, size>, 7> columns{};
        bool any = false;
        for (std::size_t lane = 0; lane < size; ++lane) {
            // Repeat the last contract to fill the last vector.
            const Contract& contract = contracts[std::min(first + lane, contracts.size() - 1U)];
            const UnitPut put = unit_put(contract);
            columns[0][lane] = put.spot;
            columns[1][lane] = put.maturity;
            columns[2][lane] = put.rate;
            columns[3][lane] = put.yield;
            columns[4][lane] = put.volatility;
            columns[5][lane] = may_exercise_early(put) ? 1.0 : 0.0;
            columns[6][lane] = unit_value(contract);
            any = any || may_exercise_early(put);
        }
        const auto column = [&](const std::size_t index) {
            V value;
            std::memcpy(&value, columns[index].data(), sizeof(value));
            return value;
        };
        const V spot = column(0);
        const V maturity = column(1);
        const V rate = column(2);
        const V yield = column(3);
        const V volatility = column(4);
        const auto can_exercise = column(5) > 0.5;
        const V log_spot = logarithm(spot);
        const V held = european(log_spot, spot, maturity, rate, yield, volatility);
        V result = held;
        if (any) {
            const V safe_rate = can_exercise ? rate : constant<V>(0.05);
            const V safe_yield = can_exercise ? yield : V{};
            const V american = early(log_spot, spot, maturity, safe_rate, safe_yield, volatility,
                                     held, can_exercise);
            result = can_exercise ? maximum(american, maximum(held, 1.0 - spot)) : held;
        }
        result = result * column(6);
        std::array<double, size> values;
        std::memcpy(values.data(), &result, sizeof(result));
        for (std::size_t lane = 0; lane < size && first + lane < contracts.size(); ++lane) {
            prices[first + lane] = values[lane];
        }
    };
    if (contracts.size() == 1U) {
        run(0U, double{});
        return;
    }
    for (std::size_t first = 0; first < contracts.size(); first += lanes) {
        run(first, Vd{});
    }
}

}  // namespace dp::fast
