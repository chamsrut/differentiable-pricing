// Confirms the reference and measures the training labels on one list of contracts (task 10A).
//
//     dp_compare_labels contracts.csv nodes iterations boundary_points price_points [method sizes]
//
// The last four numbers are the ALO setting used for the labels. The reference is ALO at its most
// accurate setting. It is compared with itself at a finer setting, with a tree, and with a grid.
// The last two share nothing with it but the model. The labels are compared with the reference, the
// tree, and the grid. The tree gives prices only: its vega is too noisy to judge anything.
//
// Everything is done twice: for the contracts of the list, and for the same contracts moved right
// next to the exercise boundary. Each line of output is one JSON object. Runs on every core;
// nothing here is timed.
//
// With a method, tree or grid, and its sizes, only that method is run, on every contract moved next
// to the boundary. Task 10B uses this for two checks that were thin in task 10A.

#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "dp/fast/alo.hpp"
#include "dp/fast/contract_file.hpp"
#include "dp/fast/pde.hpp"
#include "dp/fast/trees.hpp"
#include "errors.hpp"
#include "parallel.hpp"

namespace {

using dp::fast::AloSettings;
using dp::fast::Contract;
using dp::fast::Greeks;
using dp::fast::PdeSettings;

constexpr AloSettings finer{32, 40, 48, 512};

// The grid is slow, so it prices every fourth contract, a subset fixed before the first run.
constexpr std::size_t grid_stride = 4;

template <class Price>
[[nodiscard]] std::vector<Greeks> price_all(const std::vector<Contract>& contracts,
                                            const Price price) {
    std::vector<Greeks> results(contracts.size());
    on_all_cores(contracts.size(),
                 [&](const std::size_t index) { results[index] = price(contracts[index]); });
    return results;
}

[[nodiscard]] Greeks alo(dp::fast::AloPricer& pricer, const Contract& contract) {
    Greeks result{};
    pricer.greeks({&contract, 1U}, &result);
    return result;
}

// What exercising is worth.
[[nodiscard]] Greeks exercise(const Contract& contract) {
    const auto& input = contract.input;
    return contract.type == dp::OptionType::put ? Greeks{input.strike - input.spot, -1.0, 0.0}
                                                : Greeks{input.spot - input.strike, 1.0, 0.0};
}

[[nodiscard]] std::vector<Greeks> alo(const std::vector<Contract>& contracts,
                                      const AloSettings& settings) {
    return price_all(contracts, [&](const Contract& contract) {
        thread_local dp::fast::AloPricer pricer(settings);
        return alo(pricer, contract);
    });
}

// The contracts that may be exercised early, with new strikes, so that they lie `distance(index)`
// standard deviations from the point where the label setting exercises them. A positive distance is
// on the side where the option is held. Labels are least accurate there, and a random list almost
// never comes that close. A contract that is not exercised even with a spot and strike a factor of
// e^4 apart is left out.
template <class Distance>
[[nodiscard]] std::vector<Contract> at_the_boundary(const std::vector<Contract>& contracts,
                                                    const AloSettings& settings,
                                                    const Distance distance) {
    dp::fast::AloPricer pricer(settings);
    std::vector<Contract> result;
    for (const Contract& contract : contracts) {
        const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
        const bool put = contract.type == dp::OptionType::put;
        const auto in_the_money_by = [&](const double log_moneyness) {
            Contract moved = contract;
            moved.input.strike = spot * std::exp(put ? log_moneyness : -log_moneyness);
            return moved;
        };
        // Only an exercised option has this delta. A vega of zero would prove nothing, because far
        // in the money it is also zero for an option that is held.
        const auto exercised = [&](const double log_moneyness) {
            const Contract moved = in_the_money_by(log_moneyness);
            return std::abs(alo(pricer, moved).delta - exercise(moved).delta) < 1e-12;
        };
        double low = 0.0;
        double high = 4.0;
        if ((put ? rate : yield) <= 0.0 || !exercised(high)) {
            continue;
        }
        for (int step = 0; step < 50; ++step) {
            const double middle = 0.5 * (low + high);
            (exercised(middle) ? high : low) = middle;
        }
        result.push_back(
            in_the_money_by(low - distance(result.size()) * volatility * std::sqrt(maturity)));
    }
    return result;
}

// From 1e-6 to 0.1 standard deviations. The side changes after every fourth contract, so the grid
// prices both sides too.
[[nodiscard]] double different_distances(const std::size_t index) {
    const double distance = std::pow(10.0, -6.0 + 0.1 * static_cast<double>(index % 51U));
    return index / grid_stride % 2U == 0U ? distance : -distance;
}

void report(const std::string& name, const std::vector<Contract>& contracts,
            const std::vector<Greeks>& results, const std::vector<Greeks>& expected,
            const bool with_greeks = true) {
    std::printf("{\"compared\": \"%s\", \"contracts\": %zu, %s}\n", name.c_str(), contracts.size(),
                error_summaries(contracts, results, expected, with_greeks).c_str());
    std::fflush(stdout);
}

// Deltas and vegas are compared with a grid as means over a small interval: 2% of a standard
// deviation to either side of the spot, and 2% of the volatility to either side of it. The mean of
// a derivative follows exactly from the prices at both ends. That holds next to the exercise
// boundary too, where delta and vega have a kink, and a derivative guessed from two close prices is
// wrong.
constexpr double half_width = 0.02;

struct Shift {
    double spot;
    double volatility;
};

[[nodiscard]] Shift largest_shift(const Contract& contract) {
    const auto& input = contract.input;
    return {half_width * input.volatility * std::sqrt(input.maturity) * input.spot,
            half_width * input.volatility};
}

[[nodiscard]] Contract shifted(Contract contract, const Shift& shift) {
    contract.input.spot += shift.spot;
    contract.input.volatility += shift.volatility;
    return contract;
}

// The price, and the mean delta and vega, from many deltas and vegas.
[[nodiscard]] Greeks mean_greeks(const Contract& contract, dp::fast::AloPricer& pricer) {
    constexpr int points = 64;
    const Shift most = largest_shift(contract);
    Greeks result{alo(pricer, contract).price, 0.0, 0.0};
    for (int point = 0; point < points; ++point) {
        const double part = (2.0 * point + 1.0) / points - 1.0;
        result.delta += alo(pricer, shifted(contract, {part * most.spot, 0.0})).delta / points;
        result.vega += alo(pricer, shifted(contract, {0.0, part * most.volatility})).vega / points;
    }
    return result;
}

// The same from five prices.
[[nodiscard]] Greeks mean_greeks(const Contract& contract, const PdeSettings& grid) {
    const auto price = [&](const Shift& shift) {
        return dp::fast::pde(shifted(contract, shift), grid).price;
    };
    const auto [spot, volatility] = largest_shift(contract);
    return {price({0.0, 0.0}), (price({spot, 0.0}) - price({-spot, 0.0})) / (2.0 * spot),
            (price({0.0, volatility}) - price({0.0, -volatility})) / (2.0 * volatility)};
}

[[nodiscard]] std::vector<Greeks> mean_greeks(const std::vector<Contract>& contracts,
                                              const AloSettings& settings) {
    return price_all(contracts, [&](const Contract& contract) {
        thread_local dp::fast::AloPricer pricer(settings);
        return mean_greeks(contract, pricer);
    });
}

// `place` ends the name of every line.
void compare(const std::vector<Contract>& contracts, const AloSettings& label_settings,
             const std::string& place) {
    const auto reference = alo(contracts, dp::fast::alo_reference);
    const auto labels = alo(contracts, label_settings);
    report("finer ALO with reference" + place, contracts, alo(contracts, finer), reference);
    report("labels with reference" + place, contracts, labels, reference);

    for (const int steps : {32768, 65536, 131072}) {
        const auto tree = price_all(contracts, [&](const Contract& contract) {
            return Greeks{dp::fast::extrapolated_tree(contract, steps), 0.0, 0.0};
        });
        const std::string name = "tree " + std::to_string(steps);
        report(name + " with reference" + place, contracts, tree, reference, false);
        report("labels with " + name + place, contracts, labels, tree, false);
    }

    std::vector<Contract> subset;
    for (std::size_t index = 0; index < contracts.size(); index += grid_stride) {
        subset.push_back(contracts[index]);
    }
    const auto mean_reference = mean_greeks(subset, dp::fast::alo_reference);
    const auto mean_labels = mean_greeks(subset, label_settings);
    for (const int space : {1600, 3200, 6400}) {
        const auto grid = price_all(subset, [&](const Contract& contract) {
            return mean_greeks(contract, PdeSettings{space, space / 3});
        });
        const std::string name = "grid " + std::to_string(space) + "x" + std::to_string(space / 3);
        report(name + " with reference" + place, subset, grid, mean_reference);
        report("labels with " + name + place, subset, mean_labels, grid);
    }
}

const std::string place = " at the boundary";

// Every size of the tree is compared with the reference.
void compare_trees(const std::vector<Contract>& contracts, const std::vector<int>& sizes) {
    const auto reference = alo(contracts, dp::fast::alo_reference);
    for (const int steps : sizes) {
        const auto tree = price_all(contracts, [&](const Contract& contract) {
            return Greeks{dp::fast::extrapolated_tree(contract, steps), 0.0, 0.0};
        });
        report("tree " + std::to_string(steps) + " with reference" + place, contracts, tree,
               reference, false);
    }
}

// The labels are compared with every grid, and every grid with the one before it.
void compare_grids(const std::vector<Contract>& contracts, const AloSettings& label_settings,
                   const std::vector<int>& sizes) {
    const auto labels = mean_greeks(contracts, label_settings);
    std::vector<Greeks> before;
    for (const int space : sizes) {
        const auto grid = price_all(contracts, [&](const Contract& contract) {
            return mean_greeks(contract, PdeSettings{space, space / 3});
        });
        const std::string name = "grid " + std::to_string(space);
        report("labels with " + name + place, contracts, labels, grid);
        if (!before.empty()) {
            report(name + " with the one before" + place, contracts, grid, before);
        }
        before = grid;
    }
}

void run(const std::string& path, const AloSettings& label_settings, const std::string& method,
         const std::vector<int>& sizes) {
    const std::vector<Contract> contracts = dp::fast::read_contracts(path).contracts;
    if (method.empty()) {
        compare(contracts, label_settings, "");
    }
    const std::vector<Contract> moved =
        at_the_boundary(contracts, label_settings, different_distances);
    if (moved.empty()) {
        return;
    }
    if (method == "tree") {
        compare_trees(moved, sizes);
        return;
    }
    if (method == "grid") {
        compare_grids(moved, label_settings, sizes);
        return;
    }
    compare(moved, label_settings, place);

    // Where holding and exercising are worth the same, their deltas and vegas are equal too. This
    // tests single points and needs no other method.
    const std::vector<Contract> held =
        at_the_boundary(contracts, label_settings, [](std::size_t) { return 1e-6; });
    std::vector<Greeks> theory;
    for (const Contract& contract : held) {
        theory.push_back(exercise(contract));
    }
    report("labels with theory" + place, held, alo(held, label_settings), theory);
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const std::string method = count > 6 ? arguments[6] : "";
    if (count < 6 || count == 7 || (count > 7 && method != "tree" && method != "grid")) {
        std::cerr << "usage: dp_compare_labels contracts.csv nodes iterations boundary_points "
                     "price_points [tree|grid sizes...]\n";
        return 2;
    }
    try {
        std::vector<int> sizes;
        for (int index = 7; index < count; ++index) {
            sizes.push_back(std::stoi(arguments[index]));
        }
        run(arguments[1],
            {std::stoi(arguments[2]), std::stoi(arguments[3]), std::stoi(arguments[4]),
             std::stoi(arguments[5])},
            method, sizes);
    } catch (const std::exception& error) {
        std::cerr << "dp_compare_labels: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
