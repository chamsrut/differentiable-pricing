#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dp/binomial_tree.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/approximations.hpp"
#include "dp/fast/boundary.hpp"
#include "dp/fast/network.hpp"
#include "dp/fast/pde.hpp"
#include "dp/fast/table.hpp"
#include "dp/fast/trees.hpp"
#include "dp/finite_difference_pde.hpp"

// Every American pricer behind one interface, for the programs that compare them.

using Prices = std::function<void(std::span<const dp::fast::Contract>, double*)>;
using WithGreeks = std::function<void(std::span<const dp::fast::Contract>, dp::fast::Greeks*)>;

struct Method {
    std::string name;
    std::string setting;
    Prices prices;
    WithGreeks greeks;
    bool one_by_one{false};  // prices contracts separately, so several threads can share the work
    std::function<bool(const dp::fast::Contract&)> covers{
        [](const dp::fast::Contract&) { return true; }};
    double setup_seconds{0.0};
    std::size_t bytes{0};
    bool any_contract{
        false};  // it also prices the contracts that it does not cover, in another way
};

// Four numbers per contract: price, delta, vega, and 1 if the method covers it or 0 if it does not.
// What the method does not give is NaN, and so are delta and vega if they are not wanted.
[[nodiscard]] inline std::vector<double> result_rows(
    const Method& method, const std::vector<dp::fast::Contract>& contracts,
    const bool with_greeks) {
    constexpr double none = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::size_t> places;
    std::vector<dp::fast::Contract> priced;
    std::vector<double> rows;
    for (const dp::fast::Contract& contract : contracts) {
        const bool covered = method.covers(contract);
        if (covered || method.any_contract) {
            places.push_back(rows.size());
            priced.push_back(contract);
        }
        rows.insert(rows.end(), {none, none, none, covered ? 1.0 : 0.0});
    }
    std::vector<dp::fast::Greeks> results(priced.size(), {none, none, none});
    if (with_greeks) {
        method.greeks(priced, results.data());
    } else {
        std::vector<double> prices(priced.size());
        method.prices(priced, prices.data());
        for (std::size_t index = 0; index < prices.size(); ++index) {
            results[index].price = prices[index];
        }
    }
    for (std::size_t index = 0; index < results.size(); ++index) {
        rows[places[index]] = results[index].price;
        rows[places[index] + 1U] = results[index].delta;
        rows[places[index] + 2U] = results[index].vega;
    }
    return rows;
}

// A method that is set up only when it is needed, because filling a large table takes a while.
struct MethodMaker {
    std::string name;
    std::string setting;
    std::function<Method()> make;
};

template <class Function>
[[nodiscard]] Prices each(const Function price) {
    return [price](const std::span<const dp::fast::Contract> contracts, double* prices) {
        for (const dp::fast::Contract& contract : contracts) {
            *prices++ = price(contract);
        }
    };
}

template <class Function>
[[nodiscard]] WithGreeks each_with_greeks(const Function greeks) {
    return
        [greeks](const std::span<const dp::fast::Contract> contracts, dp::fast::Greeks* results) {
            for (const dp::fast::Contract& contract : contracts) {
                *results++ = greeks(contract);
            }
        };
}

// Sizes of the changes behind a delta and a vega: standard deviations of log-spot, and a fraction
// of the volatility.
struct Bumps {
    double spot;
    double volatility;
};

// For smooth prices. These changes cause errors of about 1e-7.
inline constexpr Bumps small_bumps{0.001, 0.001};

// For prices from a tree or a grid with this many steps, whose errors jump when an input moves the
// contract across a node. The changes are about as wide as the distance between two nodes, which
// was close to the best at every size tried.
[[nodiscard]] inline Bumps lattice_bumps(const std::size_t steps) {
    const double root = std::sqrt(static_cast<double>(steps));
    return {1.0 / root, 0.5 / root};
}

// Delta and vega from four more prices, for methods that only return a price.
[[nodiscard]] inline WithGreeks bumped(const Prices& prices, const Bumps bumps) {
    return [prices, bumps](const std::span<const dp::fast::Contract> contracts,
                           dp::fast::Greeks* const results) {
        constexpr std::size_t copies = 5;
        thread_local std::vector<dp::fast::Contract> moved;
        thread_local std::vector<double> values;
        moved.clear();
        values.resize(copies * contracts.size());
        for (const dp::fast::Contract& contract : contracts) {
            const double spot =
                bumps.spot * contract.input.volatility * std::sqrt(contract.input.maturity);
            moved.insert(moved.end(), copies, contract);
            dp::fast::Contract* const copy = moved.data() + moved.size() - copies;
            copy[1].input.spot *= 1.0 + spot;
            copy[2].input.spot *= 1.0 - spot;
            copy[3].input.volatility *= 1.0 + bumps.volatility;
            copy[4].input.volatility *= 1.0 - bumps.volatility;
        }
        prices(moved, values.data());
        for (std::size_t index = 0; index < contracts.size(); ++index) {
            const dp::fast::Contract* const copy = &moved[copies * index];
            const double* const value = &values[copies * index];
            results[index] = {
                value[0], (value[1] - value[2]) / (copy[1].input.spot - copy[2].input.spot),
                (value[3] - value[4]) / (copy[3].input.volatility - copy[4].input.volatility)};
        }
    };
}

// A tree refuses a contract when it has too few steps for it, because a probability is then outside
// (0, 1). The price at a lower volatility, behind the vega, needs the most steps.
[[nodiscard]] inline std::function<bool(const dp::fast::Contract&)> enough_steps(
    const int steps, const int fewest_steps) {
    const double lowest = 1.0 - lattice_bumps(static_cast<std::size_t>(steps)).volatility;
    return [=](const dp::fast::Contract& contract) {
        const auto& input = contract.input;
        return std::abs(input.rate - input.dividend_yield) *
                   std::sqrt(input.maturity / fewest_steps) <
               lowest * input.volatility;
    };
}

// The project's own engines, unchanged. They return a price only, so delta and vega are bumped like
// for every other such method.
[[nodiscard]] inline double existing_tree(const dp::fast::Contract& contract, const int steps) {
    const auto price = [&](const int count) {
        return dp::crr_price_only({contract.type, dp::ExerciseStyle::american, contract.input,
                                   static_cast<std::size_t>(count)})
            .price;
    };
    return 0.5 * (price(steps) + price(steps + 1));
}

// The project solves up to four times the strike. That is too close for a volatile option with a
// long maturity, where it caused most of the error, so the grid reaches at least two standard
// deviations.
[[nodiscard]] inline double existing_pde(const dp::fast::Contract& contract,
                                         const std::size_t space) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    const double top = strike * std::max(4.0, std::exp(2.0 * volatility * std::sqrt(maturity)));
    const dp::PdeContract request{contract.type,
                                  dp::ExerciseStyle::american,
                                  spot,
                                  strike,
                                  0.0,
                                  maturity,
                                  volatility,
                                  yield,
                                  {{0.0, maturity}, {0.0, -rate * maturity}},
                                  dp::CashDividendSchedule::declared_none(),
                                  dp::SettlementConvention::physical,
                                  100.0};
    try {
        return dp::finite_difference_price(request,
                                           {space, space / 2U, top, 2, 1e-11, 1.2, 200'000})
            .price;
    } catch (const dp::PdePsorFailure&) {
        return std::numeric_limits<double>::quiet_NaN();  // its equations are not solved
    }
}

[[nodiscard]] inline double seconds_since(const std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// --- One maker for every method ------------------------------------------------------------------

// The numbers of a setting such as 5/2/8/15 or 40x20x16.
template <std::size_t Count>
[[nodiscard]] std::array<int, Count> numbers(const std::string& setting, const char separator) {
    std::array<int, Count> values{};
    std::istringstream stream(setting);
    for (std::size_t index = 0; index < Count; ++index) {
        char between = separator;
        if ((index > 0U && !(stream >> between)) || between != separator ||
            !(stream >> values[index])) {
            throw std::invalid_argument("cannot read the setting " + setting);
        }
    }
    if (stream.peek() != std::istringstream::traits_type::eof()) {
        throw std::invalid_argument("cannot read the setting " + setting);
    }
    return values;
}

template <std::size_t Count>
[[nodiscard]] std::string to_text(const std::array<int, Count>& values, const char separator) {
    std::string text;
    for (const int value : values) {
        text += (text.empty() ? "" : std::string(1, separator)) + std::to_string(value);
    }
    return text;
}

// A setting may end with what its boundary starts from, if that is not the first guess of QD+.
[[nodiscard]] inline std::pair<std::string, dp::fast::Start> split_start(
    const std::string& setting) {
    using dp::fast::Start;
    for (const auto& [ending, start] :
         {std::pair<std::string, Start>{" without first guess", Start::expiry},
          {" from shared curve", Start::shared_curve}}) {
        if (setting.ends_with(ending)) {
            return {setting.substr(0, setting.size() - ending.size()), start};
        }
    }
    return {setting, Start::first_guess};
}

// For a pricer that takes whole lists, set up by `make_pricer`.
template <class MakePricer>
[[nodiscard]] MethodMaker list_pricer(const std::string& name, const std::string& setting,
                                      const MakePricer make_pricer, const std::size_t bytes = 0) {
    return {name, setting, [=] {
                const auto start = std::chrono::steady_clock::now();
                const auto pricer = make_pricer();
                Method method{name, setting,
                              [pricer](const std::span<const dp::fast::Contract> contracts,
                                       double* const prices) { pricer->price(contracts, prices); },
                              [pricer](const std::span<const dp::fast::Contract> contracts,
                                       dp::fast::Greeks* const results) {
                                  pricer->greeks(contracts, results);
                              }};
                method.setup_seconds = seconds_since(start);
                method.bytes = bytes;
                return method;
            }};
}

[[nodiscard]] inline MethodMaker alo_method(const std::string& setting) {
    const auto [nodes, iterations, boundary_points, price_points] = numbers<4>(setting, '/');
    const dp::fast::AloSettings settings{nodes, iterations, boundary_points, price_points};
    return list_pricer("ALO", setting,
                       [settings] { return std::make_shared<dp::fast::AloPricer>(settings); });
}

// ALO with everything that the network's pricer has: a faster first guess, iterations in single
// precision, and the correction for its known error at the boundary. The setting may end with
// "from shared curve".
[[nodiscard]] inline MethodMaker improved_alo_method(const std::string& setting) {
    const auto [text, start] = split_start(setting);
    const auto [nodes, iterations, boundary_points, price_points] = numbers<4>(text, '/');
    const dp::fast::AloSettings settings{nodes, iterations, boundary_points, price_points};
    return list_pricer("Improved ALO", setting, [settings, start = start] {
        return std::make_shared<dp::fast::BoundaryPricer>(
            dp::fast::alo_boundary(settings, true, start));
    });
}

// The network's pricer with the boundary of ALO at some setting, in double precision. With the
// setting of the training labels, it shows how accurate the pricer is without a network.
[[nodiscard]] inline MethodMaker exact_boundary_method(const std::string& setting) {
    const auto [nodes, iterations, boundary_points] = numbers<3>(setting, '/');
    const dp::fast::AloSettings settings{nodes, iterations, boundary_points, 15};
    return list_pricer("Exact boundary", setting, [settings] {
        return std::make_shared<dp::fast::BoundaryPricer>(dp::fast::alo_boundary(settings, false));
    });
}

// The network's pricer with a table in the network's place. The setting is the size of its grids,
// such as 40x20x16, which "without first guess" or "from shared curve" may follow. All pricers that
// one maker makes share the table, which the first one fills.
[[nodiscard]] inline MethodMaker boundary_table_method(const std::string& setting) {
    const auto [text, start] = split_start(setting);
    const std::array<int, 3> points = numbers<3>(text, 'x');
    struct Table {
        std::once_flag filled;
        std::shared_ptr<const dp::fast::BoundarySource> source;
    };
    return list_pricer(
        "Boundary table", setting,
        [points, start = start, table = std::make_shared<Table>()] {
            std::call_once(table->filled,
                           [&] { table->source = dp::fast::boundary_table(points, start); });
            return std::make_shared<dp::fast::BoundaryPricer>(table->source);
        },
        dp::fast::boundary_table_bytes(points));
}

// `folder` holds the model.
[[nodiscard]] inline MethodMaker network_method(const std::string& folder) {
    return {
        "Network", folder, [folder] {
            const auto start = std::chrono::steady_clock::now();
            const auto pricer = std::make_shared<dp::fast::NetworkPricer>(folder);
            return Method{
                "Network",
                folder,
                [pricer](const std::span<const dp::fast::Contract> contracts,
                         double* const prices) { pricer->price(contracts, prices); },
                [pricer](const std::span<const dp::fast::Contract> contracts,
                         dp::fast::Greeks* const results) { pricer->greeks(contracts, results); },
                false,
                [pricer](const dp::fast::Contract& contract) { return pricer->covers(contract); },
                seconds_since(start),
                pricer->weights() * sizeof(float),
                true};
        }};
}

// The methods and settings of task 10A.
[[nodiscard]] inline std::vector<MethodMaker> baseline_methods() {
    std::vector<MethodMaker> makers;
    const auto add = [&](const std::string& name, const std::string& setting, const Prices& prices,
                         const WithGreeks& greeks, const bool one_by_one,
                         const std::function<bool(const dp::fast::Contract&)>& covers) {
        makers.push_back({name, setting, [=] {
                              return Method{name, setting, prices, greeks, one_by_one, covers};
                          }});
    };
    const auto every_contract = [](const dp::fast::Contract&) { return true; };

    for (const int steps : {64, 256, 512, 1024}) {
        const Prices prices = each(
            [steps](const dp::fast::Contract& contract) { return existing_tree(contract, steps); });
        add("Existing tree", std::to_string(steps), prices,
            bumped(prices, lattice_bumps(static_cast<std::size_t>(steps))), true,
            enough_steps(steps, steps));
    }
    for (const std::size_t space : {50U, 100U, 200U, 400U}) {
        const Prices prices = each(
            [space](const dp::fast::Contract& contract) { return existing_pde(contract, space); });
        add("Existing PDE", std::to_string(space) + "x" + std::to_string(space / 2U), prices,
            bumped(prices, lattice_bumps(space)), true, every_contract);
    }
    for (const int steps : {16, 64, 256, 1024, 4096}) {
        add("Vectorized tree", std::to_string(steps),
            each([steps](const dp::fast::Contract& contract) {
                return dp::fast::averaged_tree(contract, steps);
            }),
            each_with_greeks([steps](const dp::fast::Contract& contract) {
                return dp::fast::averaged_tree_greeks(contract, steps);
            }),
            true, enough_steps(steps, steps));
    }
    for (const int steps : {32, 64, 128, 256, 512, 1024, 2048}) {
        add("Extrapolated tree", std::to_string(steps),
            each([steps](const dp::fast::Contract& contract) {
                return dp::fast::extrapolated_tree(contract, steps);
            }),
            each_with_greeks([steps](const dp::fast::Contract& contract) {
                return dp::fast::extrapolated_tree_greeks(contract, steps);
            }),
            true, enough_steps(steps, steps / 2));
    }
    for (const dp::fast::PdeSettings settings :
         {dp::fast::PdeSettings{50, 16}, {100, 32}, {200, 64}, {400, 128}, {800, 256}}) {
        add("Direct-solve PDE",
            std::to_string(settings.space) + "x" + std::to_string(settings.time),
            each([settings](const dp::fast::Contract& contract) {
                return dp::fast::pde(contract, settings).price;
            }),
            each_with_greeks([settings](const dp::fast::Contract& contract) {
                return dp::fast::pde_greeks(contract, settings);
            }),
            true, every_contract);
    }
    for (const char* const setting : {"2/1/8/8", "3/1/8/8", "4/1/8/8", "5/2/8/16", "6/3/8/16",
                                      "7/4/8/16", "8/5/8/24", "12/8/16/32", "16/10/16/96"}) {
        makers.push_back(alo_method(setting));
    }
    for (const auto& [name, prices] : {std::pair{"European floor", &dp::fast::european_floor},
                                       {"Bjerksund-Stensland", &dp::fast::bjerksund_stensland},
                                       {"QD+", &dp::fast::qd_plus}}) {
        add(name, "-", prices, bumped(prices, small_bumps), false, every_contract);
    }
    // The axes cover the strata of configs/american_dataset_v2.toml.
    for (const auto& points : {std::array{31, 10, 20, 8}, std::array{41, 12, 24, 12},
                               std::array{61, 16, 32, 16}, std::array{81, 28, 56, 20}}) {
        const std::string name = "Interpolation table";
        const std::string setting = to_text(points, 'x');
        makers.push_back(
            {name, setting, [=] {
                 const auto start = std::chrono::steady_clock::now();
                 const auto table = std::make_shared<dp::fast::PriceTable>(std::array{
                     dp::fast::Axis{-5.2, 5.2, points[0]}, dp::fast::Axis{0.0, 2.8, points[1]},
                     dp::fast::Axis{-2.8, 2.8, points[2]}, dp::fast::Axis{0.0025, 1.4, points[3]}});
                 const double seconds = seconds_since(start);
                 const Prices prices = [table](const std::span<const dp::fast::Contract> contracts,
                                               double* const values) {
                     table->price(contracts, values);
                 };
                 return Method{name,
                               setting,
                               prices,
                               bumped(prices, small_bumps),
                               false,
                               [table](const dp::fast::Contract& contract) {
                                   // With room for the changes behind the Greeks.
                                   dp::fast::Contract low = contract;
                                   dp::fast::Contract high = contract;
                                   low.input.volatility *= 0.99;
                                   high.input.volatility *= 1.01;
                                   return table->covers(low) && table->covers(high);
                               },
                               seconds,
                               table->bytes()};
             }});
    }
    return makers;
}

[[nodiscard]] inline MethodMaker find_method(const std::string& name, const std::string& setting) {
    if (name == "ALO") {
        return alo_method(setting);
    }
    if (name == "Improved ALO") {
        return improved_alo_method(setting);
    }
    if (name == "Exact boundary") {
        return exact_boundary_method(setting);
    }
    if (name == "Boundary table") {
        return boundary_table_method(setting);
    }
    if (name == "Network") {
        return network_method(setting);
    }
    for (const MethodMaker& maker : baseline_methods()) {
        if (maker.name == name && maker.setting == setting) {
            return maker;
        }
    }
    throw std::invalid_argument("unknown method: " + name + " " + setting);
}
