// Moves contracts close to their exercise boundary and labels them again (task 10B).
//
//     dp_near_boundary SEED COUNT MOST_DEVIATIONS LARGEST_LOG_MONEYNESS NODES ITERATIONS
//                      BOUNDARY_POINTS PRICE_POINTS < contracts > rows
//
// Uses the first COUNT contracts that can be exercised early. Each gets a new strike that puts it
// at a random distance of 0 to MOST_DEVIATIONS standard deviations from the boundary, on the side
// where the option is held. With 0 it is right at the boundary. If its log-moneyness would then be
// too large, it is skipped. The last four numbers are the ALO setting of the labels, which also
// gives the boundary. rows.hpp describes the input. The output repeats it with the new strike,
// followed by price, delta, and vega. Like the dataset, it is the same on every x86-64 machine with
// AVX2.

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "../src/unit_put.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/boundary.hpp"
#include "rows.hpp"
#include "sampling.hpp"

namespace {

static_assert(dp::fast::portable, "link dp_fast_portable, or files differ between machines");

void run(const std::uint64_t seed, const std::size_t count, const double most_deviations,
         const double largest_log_moneyness, const dp::fast::AloSettings& label) {
    const dp::fast::FlushDenormals flush;
    constexpr int price_points = 15;  // any: only the boundary now is used
    const auto solver = dp::fast::alo_boundary(
        {label.nodes, label.iterations, label.boundary_points, price_points}, false);

    std::vector<dp::fast::Contract> moved;
    std::size_t used = 0;
    const std::vector<dp::fast::Contract> contracts = read_rows();
    for (std::size_t row = 0; row < contracts.size() && used < count; ++row) {
        dp::fast::Contract contract = contracts[row];
        const dp::fast::UnitPut put = dp::fast::unit_put(contract);
        if (!dp::fast::may_exercise_early(put)) {
            continue;
        }
        ++used;
        const dp::fast::Scaled same =
            dp::fast::scaled(put.rate * put.maturity, put.yield * put.maturity,
                             put.volatility * dp::fast::square_root(put.maturity));
        std::array<double, price_points + 1> gaps{};
        solver->find(same, gaps.data());
        const double distance = RowRandom(seed, 0, row).between(0.0, most_deviations);
        // ln(spot / strike) of the unit put. A call has spot and strike swapped.
        const double log_moneyness = (distance - gaps[price_points]) * same.deviation;
        if (std::abs(log_moneyness) > largest_log_moneyness) {
            continue;
        }
        const double sign = contract.type == dp::OptionType::put ? -1.0 : 1.0;
        contract.input.strike = contract.input.spot * dp::fast::exponential(sign * log_moneyness);
        moved.push_back(contract);
    }

    std::vector<dp::fast::Greeks> labels(moved.size());
    dp::fast::AloPricer(label).greeks(moved, labels.data());
    std::vector<double> output;
    for (std::size_t row = 0; row < moved.size(); ++row) {
        const auto& [type, input] = moved[row];
        const auto& [price, delta, vega] = labels[row];
        output.insert(output.end(), {type == dp::OptionType::put ? 0.0 : 1.0, input.spot,
                                     input.strike, input.maturity, input.rate, input.dividend_yield,
                                     input.volatility, price, delta, vega});
    }
    write_numbers(output);
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count != 9) {
        std::cerr << "usage: dp_near_boundary SEED COUNT MOST_DEVIATIONS LARGEST_LOG_MONEYNESS "
                     "NODES ITERATIONS BOUNDARY_POINTS PRICE_POINTS < contracts > rows\n";
        return 2;
    }
    try {
        const auto number = [&](const int index) { return std::stoi(arguments[index]); };
        run(std::stoull(arguments[1]), std::stoull(arguments[2]), std::stod(arguments[3]),
            std::stod(arguments[4]), {number(5), number(6), number(7), number(8)});
    } catch (const std::exception& error) {
        std::cerr << "dp_near_boundary: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
