#pragma once

#include <cmath>
#include <stdexcept>

#include "dp/fast/contract.hpp"

namespace dp::fast {

// Every pricer calls this first. The vector functions limit their inputs, which would turn a NaN
// into an ordinary number, and an infinite input could give a finite price.
inline void validate(const Contract& contract) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    if (!(spot > 0.0 && strike > 0.0 && maturity > 0.0 && volatility > 0.0)) {
        throw std::invalid_argument("spot, strike, maturity, and volatility must be positive");
    }
    if (!std::isfinite(spot + strike + maturity + std::abs(rate) + std::abs(yield) + volatility)) {
        throw std::invalid_argument("a contract holds a number that is not finite");
    }
}

}  // namespace dp::fast
