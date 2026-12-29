#pragma once

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "dp/fast/contract.hpp"

// Contracts and results as raw doubles on standard input and output, for the Python scripts.

[[nodiscard]] inline std::vector<double> read_numbers() {
    std::vector<double> numbers;
    std::vector<double> buffer(1U << 15U);
    while (const std::size_t count =
               std::fread(buffer.data(), sizeof(double), buffer.size(), stdin)) {
        numbers.insert(numbers.end(), buffer.begin(),
                       buffer.begin() + static_cast<std::ptrdiff_t>(count));
    }
    if (std::ferror(stdin) != 0) {
        throw std::runtime_error("cannot read the input");
    }
    return numbers;
}

// Seven numbers per contract: type (0 for a put, 1 for a call), spot, strike, maturity, rate,
// dividend yield, and volatility.
[[nodiscard]] inline std::vector<dp::fast::Contract> read_rows() {
    constexpr std::size_t columns = 7;
    const std::vector<double> numbers = read_numbers();
    if (numbers.size() % columns != 0U) {
        throw std::runtime_error("cannot read the contracts");
    }
    std::vector<dp::fast::Contract> contracts;
    for (std::size_t row = 0; row < numbers.size(); row += columns) {
        const double* const value = &numbers[row];
        if (value[0] != 0.0 && value[0] != 1.0) {
            throw std::runtime_error("a type must be 0 for a put or 1 for a call");
        }
        contracts.push_back({value[0] == 0.0 ? dp::OptionType::put : dp::OptionType::call,
                             {value[1], value[2], value[3], value[4], value[5], value[6]}});
    }
    return contracts;
}

inline void write_numbers(const std::vector<double>& numbers) {
    if (std::fwrite(numbers.data(), sizeof(double), numbers.size(), stdout) != numbers.size() ||
        std::fflush(stdout) != 0) {
        throw std::runtime_error("cannot write the output");
    }
}
