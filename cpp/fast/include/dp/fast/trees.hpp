#pragma once

#include "dp/fast/contract.hpp"

// American prices on a recombining Cox-Ross-Rubinstein lattice.
//
// Only spots within eight standard deviations of the expected path are visited. The probability of
// leaving that band is below 1e-14, so prices do not change, and the work grows like N^1.5 instead
// of N^2.
namespace dp::fast {

// The same price as dp::crr_price_only, faster.
[[nodiscard]] double crr_tree(const Contract& contract, int steps);

// The project's label policy: the average of the N-step and (N+1)-step prices.
[[nodiscard]] double averaged_tree(const Contract& contract, int steps);
[[nodiscard]] Greeks averaged_tree_greeks(const Contract& contract, int steps);

// Black-Scholes prices replace the last step, which removes most of the oscillation in N. The
// error that is left falls like 1/N, so twice the N-step price minus the N/2-step price cancels it.
[[nodiscard]] double smoothed_tree(const Contract& contract, int steps);
[[nodiscard]] double extrapolated_tree(const Contract& contract, int steps);
[[nodiscard]] Greeks extrapolated_tree_greeks(const Contract& contract, int steps);

}  // namespace dp::fast
