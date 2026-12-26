#pragma once

#include <filesystem>
#include <memory>
#include <span>

#include "dp/fast/contract.hpp"

// American prices from a small network (task 10B). Python trains it, and this code uses it.
//
// The model is a folder with three files:
//
//     manifest.txt       what the model is, one setting per line
//     weights.bin        its weights, as little-endian single-precision numbers
//     test_vectors.csv   contracts with the results that Python computed
//
// The manifest holds the SHA-256 digests of the other two, and its last line is the digest of all
// lines above it. A changed file is therefore refused.
namespace dp::fast {

// The largest difference from Python on a test vector. Prices and vegas are divided by
// spot * exp(-yield * maturity), and deltas by exp(-yield * maturity).
inline constexpr Greeks model_tolerance{5e-7, 1e-5, 1e-4};

// Use one object per thread.
class NetworkPricer {
   public:
    // Throws std::runtime_error if a file is missing or was changed, if the model needs something
    // that this code cannot do, or if a test vector gives another result here than in Python.
    explicit NetworkPricer(const std::filesystem::path& folder);
    NetworkPricer(NetworkPricer&&) noexcept;
    NetworkPricer& operator=(NetworkPricer&&) noexcept;
    ~NetworkPricer();

    void price(std::span<const Contract> contracts, double* prices);
    void greeks(std::span<const Contract> contracts, Greeks* results);

    // Whether the training data covers this contract. If not, the method behind the training labels
    // prices it instead of the network. That takes about 40 us, or 110 us with the Greeks.
    [[nodiscard]] bool covers(const Contract& contract) const;

    [[nodiscard]] std::size_t weights() const;

   private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

}  // namespace dp::fast
