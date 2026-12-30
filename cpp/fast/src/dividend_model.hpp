#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "dp/fast/dividend_put.hpp"
#include "dp/fast/dividends.hpp"

// Reads the folder of a network for cash dividends (task 10C). Python writes it:
//
//     manifest.txt       what the network is, one setting per line, always in the same order
//     weights.bin        its weights, as little-endian single-precision numbers
//     test_vectors.csv   puts with the results that Python computed
//
// The manifest holds the SHA-256 digests of the other two, and its last line is the digest of all
// lines above it. A changed file is therefore refused. There are two forms of networks, and both
// headers describe the order of the weights:
//
//     corrects_start_curve      dividend_network.hpp, with the hidden units in each half
//     value_of_early_exercise   dividend_plain_network.hpp, the control, with the numbers that it
//                               remembers and the units in each of its two layers
//
// Each form has its own hidden units, and the manifest names them.
namespace dp::fast {

// A put with a strike of 1.
struct DividendTest {
    DividendProblem problem;
    double spot;
    AllGreeks expected;
};

struct DividendModel {
    std::string form;
    std::vector<std::size_t> widths;
    std::vector<double> weights;
    // Which options the network is made for, and the wider range in which it was trained: the
    // numbers of a DividendRange, in the order of apps/dividend_sampling.hpp.
    std::vector<double> promised;
    std::vector<double> trained;
    std::vector<DividendTest> tests;
};

// Throws std::runtime_error if anything is missing, unknown, or changed.
[[nodiscard]] DividendModel read_dividend_model(const std::filesystem::path& folder);

}  // namespace dp::fast
