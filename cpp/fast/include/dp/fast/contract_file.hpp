#pragma once

#include <filesystem>
#include <vector>

#include "dp/fast/contract.hpp"

namespace dp::fast {

struct ContractFile {
    std::vector<Contract> contracts;
    std::vector<double> prices;  // from the eighth column, or empty without one
};

// Reads a CSV file with a header line and the columns type (put or call), spot, strike, maturity,
// rate, dividend_yield, volatility, and optionally a price from another source.
[[nodiscard]] ContractFile read_contracts(const std::filesystem::path& path);

}  // namespace dp::fast
