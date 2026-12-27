#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "dp/fast/contract.hpp"

// Reads the folder of a model, described in dp/fast/network.hpp.
namespace dp::fast {

enum class Form {
    corrects_first_guess,   // a correction to the QD+ boundary
    whole_boundary,         // the boundary itself, of which only the value at expiry is built in
    corrects_shared_curve,  // a correction to the curve in shared_curve.hpp
    premium,                // the value of early exercise, without a boundary
};

struct Interval {
    double low;
    double high;
};

// Part of the training data: contracts of one type with every input in its interval.
struct TrainedBox {
    dp::OptionType type;
    Interval log_moneyness;  // ln(spot / strike)
    Interval maturity;
    Interval rate;
    Interval yield;
    Interval volatility;
};

struct Model {
    Form form;
    std::array<Interval, 4> inputs;   // the ranges that are scaled to between -1 and 1
    std::vector<std::size_t> widths;  // of the inputs, every hidden layer, and the outputs
    // Layer by layer: the weights, one row per output, and then the constants.
    std::vector<double> weights;
    double largest_deviation;  // of the log-moneyness, in standard deviations
    std::vector<TrainedBox> trained;
    std::vector<Contract> test_contracts;
    std::vector<Greeks> test_results;
};

// Throws std::runtime_error if anything is missing, unknown, or changed.
[[nodiscard]] Model read_model(const std::filesystem::path& folder);

}  // namespace dp::fast
