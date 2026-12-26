// Confirms the reference and measures the training labels on one list of contracts (task 10A).
//
//     dp_compare_labels contracts.csv nodes iterations boundary_points price_points
//
// The last four numbers are the ALO setting used for the labels. The reference is ALO at its most
// accurate setting. It is compared with itself at a finer setting, with a lattice, and with a grid.
// The last two share nothing with it but the model. The labels are then compared with all of them.
// The lattice gives prices only: its vega is too noisy to judge anything. Each line of output is
// one JSON object. Runs on every core; nothing here is timed.

#include <atomic>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "dp/fast/alo.hpp"
#include "dp/fast/contract_file.hpp"
#include "dp/fast/pde.hpp"
#include "dp/fast/trees.hpp"
#include "errors.hpp"

namespace {

using dp::fast::AloSettings;
using dp::fast::Contract;
using dp::fast::Greeks;

constexpr AloSettings finer{32, 40, 48, 160};

// The grid is slow, so it prices every fourth contract, a subset fixed before the first run.
constexpr std::size_t grid_stride = 4;

template <class Price>
[[nodiscard]] std::vector<Greeks> on_all_cores(const std::vector<Contract>& contracts,
                                               const Price price) {
    std::vector<Greeks> results(contracts.size());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    for (unsigned int count = std::max(1U, std::thread::hardware_concurrency()); count > 0U;
         --count) {
        threads.emplace_back([&] {
            const dp::fast::FlushDenormals flush;
            for (std::size_t index = next++; index < contracts.size(); index = next++) {
                results[index] = price(contracts[index]);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    return results;
}

[[nodiscard]] std::vector<Greeks> alo(const std::vector<Contract>& contracts,
                                      const AloSettings& settings) {
    return on_all_cores(contracts, [&](const Contract& contract) {
        thread_local dp::fast::AloPricer pricer(settings);
        Greeks result{};
        pricer.greeks({&contract, 1U}, &result);
        return result;
    });
}

[[nodiscard]] std::vector<Greeks> every(const std::vector<Greeks>& all, const std::size_t stride) {
    std::vector<Greeks> chosen;
    for (std::size_t index = 0; index < all.size(); index += stride) {
        chosen.push_back(all[index]);
    }
    return chosen;
}

void report(const std::string& name, const std::vector<Contract>& contracts,
            const std::vector<Greeks>& results, const std::vector<Greeks>& expected,
            const bool with_greeks = true) {
    std::printf("{\"compared\": \"%s\", \"contracts\": %zu, %s}\n", name.c_str(), contracts.size(),
                error_summaries(contracts, results, expected, with_greeks).c_str());
    std::fflush(stdout);
}

void run(const std::string& path, const AloSettings& label_settings) {
    const std::vector<Contract> contracts = dp::fast::read_contracts(path).contracts;
    std::vector<Contract> subset;
    for (std::size_t index = 0; index < contracts.size(); index += grid_stride) {
        subset.push_back(contracts[index]);
    }

    const auto reference = alo(contracts, dp::fast::alo_reference);
    const auto labels = alo(contracts, label_settings);
    const auto subset_reference = every(reference, grid_stride);
    const auto subset_labels = every(labels, grid_stride);
    report("finer ALO with reference", contracts, alo(contracts, finer), reference);
    report("labels with reference", contracts, labels, reference);
    for (const int steps : {16384, 32768, 65536}) {
        const auto tree = on_all_cores(contracts, [&](const Contract& contract) {
            return Greeks{dp::fast::extrapolated_tree(contract, steps), 0.0, 0.0};
        });
        const std::string name = "tree " + std::to_string(steps);
        report(name + " with reference", contracts, tree, reference, false);
        report("labels with " + name, contracts, labels, tree, false);
    }
    for (const int space : {800, 1600, 3200}) {
        const auto grid = on_all_cores(subset, [&](const Contract& contract) {
            return dp::fast::pde_greeks(contract, {space, space / 3});
        });
        const std::string name = "grid " + std::to_string(space) + "x" + std::to_string(space / 3);
        report(name + " with reference", subset, grid, subset_reference);
        report("labels with " + name, subset, subset_labels, grid);
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count != 6) {
        std::cerr << "usage: dp_compare_labels contracts.csv nodes iterations boundary_points "
                     "price_points\n";
        return 2;
    }
    try {
        run(arguments[1], {std::stoi(arguments[2]), std::stoi(arguments[3]),
                           std::stoi(arguments[4]), std::stoi(arguments[5])});
    } catch (const std::exception& error) {
        std::cerr << "dp_compare_labels: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
