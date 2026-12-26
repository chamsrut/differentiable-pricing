#pragma once

#include <span>

#include "dp/fast/contract.hpp"

// Closed-form approximations of American prices, from the cheapest to the most accurate. They
// price whole vectors of contracts at once.
namespace dp::fast {

// The European price or the exercise value, whichever is larger. Never above the true price.
void european_floor(std::span<const Contract> contracts, double* prices);

// Bjerksund and Stensland, "Closed-form approximation of American options" (1993): the value of
// exercising at one constant boundary, or the floor above if that is worth more. Never above the
// true price.
void bjerksund_stensland(std::span<const Contract> contracts, double* prices);

// Li's QD+ approximation (2010), which ALO also starts from.
void qd_plus(std::span<const Contract> contracts, double* prices);

}  // namespace dp::fast
