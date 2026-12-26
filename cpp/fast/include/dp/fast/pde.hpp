#pragma once

#include <span>

#include "dp/fast/contract.hpp"
#include "dp/finite_difference_pde.hpp"

// American prices from the Black-Scholes equation on a grid in log-spot, with Crank-Nicolson time
// steps. Early exercise is part of the tridiagonal solve (Brennan and Schwartz), so no iteration is
// needed. That is exact when a single boundary separates holding from exercising.
//
// Each price combines two grids. The error falls fourfold when both sizes double, so four thirds of
// the fine price minus one third of the coarse one cancels its leading part.
//
// Dividends follow docs/pde-numerical-contract.md: the spot falls by the cash amount at each
// ex-date, exercise just before it is allowed, and the shifted value comes from a limited cubic.
namespace dp::fast {

// Size of the fine grid. The coarse one has half as many intervals and steps.
struct PdeSettings {
    int space;  // intervals in log-spot
    int time;   // time steps
};

struct PdeResult {
    double price;
    double delta;
    // Times at which exercised and held grid points were not two separate blocks. The direct solve
    // is only trusted when this is zero.
    int mixed_steps;
};

// `dividends` are sorted, positive, and paid strictly before expiry. A continuous yield in the
// contract is added to them.
[[nodiscard]] PdeResult pde(const Contract& contract, const PdeSettings& settings,
                            std::span<const dp::CashDividend> dividends = {});
[[nodiscard]] Greeks pde_greeks(const Contract& contract, const PdeSettings& settings,
                                std::span<const dp::CashDividend> dividends = {});

}  // namespace dp::fast
