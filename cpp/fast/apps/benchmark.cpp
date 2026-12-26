// Measures the error or the time of every American pricer on one list of contracts.
//
//     dp_benchmark contracts.csv --errors   on all cores, against ALO at its most accurate setting
//     dp_benchmark contracts.csv --times    on one core, so nothing else should be running
//
// Each line of output is one JSON object: first the machine, then one per method and setting. Every
// method has its error measured on every contract of the list, except that the table leaves out
// contracts outside its axes.

#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "dp/binomial_tree.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/approximations.hpp"
#include "dp/fast/contract_file.hpp"
#include "dp/fast/pde.hpp"
#include "dp/fast/table.hpp"
#include "dp/fast/trees.hpp"
#include "dp/finite_difference_pde.hpp"
#include "errors.hpp"
#include "parallel.hpp"

namespace {

using dp::fast::Contract;
using dp::fast::Greeks;

using Prices = std::function<void(std::span<const Contract>, double*)>;
using WithGreeks = std::function<void(std::span<const Contract>, Greeks*)>;

struct Method {
    std::string name;
    std::string setting;
    Prices prices;
    WithGreeks greeks;
    bool one_by_one{false};  // prices contracts separately, so several threads can share the work
    std::function<bool(const Contract&)> covers{[](const Contract&) { return true; }};
    double setup_seconds{0.0};
    std::size_t bytes{0};
};

// --- Methods -------------------------------------------------------------------------------------

template <class Function>
[[nodiscard]] Prices each(const Function price) {
    return [price](const std::span<const Contract> contracts, double* prices) {
        for (const Contract& contract : contracts) {
            *prices++ = price(contract);
        }
    };
}

template <class Function>
[[nodiscard]] WithGreeks each_with_greeks(const Function greeks) {
    return [greeks](const std::span<const Contract> contracts, Greeks* results) {
        for (const Contract& contract : contracts) {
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
constexpr Bumps small_bumps{0.001, 0.001};

// For prices from a tree or a grid with this many steps, whose errors jump when an input moves the
// contract across a node. The changes are about as wide as the distance between two nodes, which
// was close to the best at every size tried.
[[nodiscard]] Bumps lattice_bumps(const std::size_t steps) {
    const double root = std::sqrt(static_cast<double>(steps));
    return {1.0 / root, 0.5 / root};
}

// Delta and vega from four more prices, for methods that only return a price.
[[nodiscard]] WithGreeks bumped(const Prices& prices, const Bumps bumps) {
    return [prices, bumps](const std::span<const Contract> contracts, Greeks* const results) {
        constexpr std::size_t copies = 5;
        thread_local std::vector<Contract> moved;
        thread_local std::vector<double> values;
        moved.clear();
        values.resize(copies * contracts.size());
        for (const Contract& contract : contracts) {
            const double spot =
                bumps.spot * contract.input.volatility * std::sqrt(contract.input.maturity);
            moved.insert(moved.end(), copies, contract);
            Contract* const copy = moved.data() + moved.size() - copies;
            copy[1].input.spot *= 1.0 + spot;
            copy[2].input.spot *= 1.0 - spot;
            copy[3].input.volatility *= 1.0 + bumps.volatility;
            copy[4].input.volatility *= 1.0 - bumps.volatility;
        }
        prices(moved, values.data());
        for (std::size_t index = 0; index < contracts.size(); ++index) {
            const Contract* const copy = &moved[copies * index];
            const double* const value = &values[copies * index];
            results[index] = {
                value[0], (value[1] - value[2]) / (copy[1].input.spot - copy[2].input.spot),
                (value[3] - value[4]) / (copy[3].input.volatility - copy[4].input.volatility)};
        }
    };
}

// A tree refuses a contract when it has too few steps for it, because a probability is then outside
// (0, 1). The price at a lower volatility, behind the vega, needs the most steps.
[[nodiscard]] std::function<bool(const Contract&)> enough_steps(const int steps,
                                                                const int fewest_steps) {
    const double lowest = 1.0 - lattice_bumps(static_cast<std::size_t>(steps)).volatility;
    return [=](const Contract& contract) {
        const auto& input = contract.input;
        return std::abs(input.rate - input.dividend_yield) *
                   std::sqrt(input.maturity / fewest_steps) <
               lowest * input.volatility;
    };
}

// The project's own engines, unchanged. They return a price only, so delta and vega are bumped like
// for every other such method.
[[nodiscard]] double existing_tree(const Contract& contract, const int steps) {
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
[[nodiscard]] double existing_pde(const Contract& contract, const std::size_t space) {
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
    return dp::finite_difference_price(request, {space, space / 2U, top, 2, 1e-11, 1.2, 200'000})
        .price;
}

[[nodiscard]] double seconds_since(const std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

[[nodiscard]] std::vector<Method> all_methods() {
    std::vector<Method> methods;
    const auto add = [&](Method method) { methods.push_back(std::move(method)); };

    for (const int steps : {64, 256, 512, 1024}) {
        const Prices prices =
            each([steps](const Contract& contract) { return existing_tree(contract, steps); });
        add({"Existing tree", std::to_string(steps), prices,
             bumped(prices, lattice_bumps(static_cast<std::size_t>(steps))), true,
             enough_steps(steps, steps)});
    }
    for (const std::size_t space : {50U, 100U, 200U, 400U}) {
        const Prices prices =
            each([space](const Contract& contract) { return existing_pde(contract, space); });
        add({"Existing PDE", std::to_string(space) + "x" + std::to_string(space / 2U), prices,
             bumped(prices, lattice_bumps(space)), true});
    }
    for (const int steps : {16, 64, 256, 1024, 4096}) {
        add({"Vectorized tree", std::to_string(steps), each([steps](const Contract& contract) {
                 return dp::fast::averaged_tree(contract, steps);
             }),
             each_with_greeks([steps](const Contract& contract) {
                 return dp::fast::averaged_tree_greeks(contract, steps);
             }),
             true, enough_steps(steps, steps)});
    }
    for (const int steps : {32, 64, 128, 256, 512, 1024, 2048}) {
        add({"Extrapolated tree", std::to_string(steps), each([steps](const Contract& contract) {
                 return dp::fast::extrapolated_tree(contract, steps);
             }),
             each_with_greeks([steps](const Contract& contract) {
                 return dp::fast::extrapolated_tree_greeks(contract, steps);
             }),
             true, enough_steps(steps, steps / 2)});
    }
    for (const dp::fast::PdeSettings settings :
         {dp::fast::PdeSettings{50, 16}, {100, 32}, {200, 64}, {400, 128}, {800, 256}}) {
        add({"Direct-solve PDE",
             std::to_string(settings.space) + "x" + std::to_string(settings.time),
             each([settings](const Contract& contract) {
                 return dp::fast::pde(contract, settings).price;
             }),
             each_with_greeks([settings](const Contract& contract) {
                 return dp::fast::pde_greeks(contract, settings);
             }),
             true});
    }
    for (const dp::fast::AloSettings& settings : {dp::fast::AloSettings{2, 1, 8, 8},
                                                  {3, 1, 8, 8},
                                                  {4, 1, 8, 8},
                                                  {5, 2, 8, 16},
                                                  {6, 3, 8, 16},
                                                  {7, 4, 8, 16},
                                                  {8, 5, 8, 24},
                                                  {12, 8, 16, 32},
                                                  {16, 10, 16, 96}}) {
        const auto start = std::chrono::steady_clock::now();
        const auto pricer = std::make_shared<dp::fast::AloPricer>(settings);
        add({"ALO",
             std::to_string(settings.nodes) + "/" + std::to_string(settings.iterations) + "/" +
                 std::to_string(settings.boundary_points) + "/" +
                 std::to_string(settings.price_points),
             [pricer](const std::span<const Contract> contracts, double* const prices) {
                 pricer->price(contracts, prices);
             },
             [pricer](const std::span<const Contract> contracts, Greeks* const results) {
                 pricer->greeks(contracts, results);
             },
             false, [](const Contract&) { return true; }, seconds_since(start)});
    }
    for (const auto& [name, prices] : {std::pair{"European floor", &dp::fast::european_floor},
                                       {"Bjerksund-Stensland", &dp::fast::bjerksund_stensland},
                                       {"QD+", &dp::fast::qd_plus}}) {
        add({name, "-", prices, bumped(prices, small_bumps)});
    }
    // The axes cover the strata of configs/american_dataset_v2.toml.
    for (const auto& points : {std::array{31, 10, 20, 8}, std::array{41, 12, 24, 12},
                               std::array{61, 16, 32, 16}, std::array{81, 28, 56, 20}}) {
        const auto start = std::chrono::steady_clock::now();
        const auto table = std::make_shared<dp::fast::PriceTable>(std::array{
            dp::fast::Axis{-5.2, 5.2, points[0]}, dp::fast::Axis{0.0, 2.8, points[1]},
            dp::fast::Axis{-2.8, 2.8, points[2]}, dp::fast::Axis{0.0025, 1.4, points[3]}});
        const double seconds = seconds_since(start);
        const Prices prices = [table](const std::span<const Contract> contracts,
                                      double* const values) { table->price(contracts, values); };
        add({"Interpolation table",
             std::to_string(points[0]) + "x" + std::to_string(points[1]) + "x" +
                 std::to_string(points[2]) + "x" + std::to_string(points[3]),
             prices, bumped(prices, small_bumps), false,
             [table](const Contract& contract) {
                 // With room for the changes behind the Greeks.
                 Contract low = contract;
                 Contract high = contract;
                 low.input.volatility *= 0.99;
                 high.input.volatility *= 1.01;
                 return table->covers(low) && table->covers(high);
             },
             seconds, table->bytes()});
    }
    return methods;
}

// --- Times ---------------------------------------------------------------------------------------

[[nodiscard]] unsigned long long ticks() {
    _mm_lfence();
    const unsigned long long now = __rdtsc();
    _mm_lfence();
    return now;
}

[[nodiscard]] double nanoseconds_per_tick() {
    static const double result = [] {
        const auto start = std::chrono::steady_clock::now();
        const unsigned long long first = ticks();
        while (seconds_since(start) < 0.1) {
        }
        const unsigned long long last = ticks();
        return seconds_since(start) * 1e9 / static_cast<double>(last - first);
    }();
    return result;
}

// What reading the clock twice costs. It is subtracted from every measurement.
[[nodiscard]] double clock_ticks() {
    static const double result = [] {
        std::vector<double> empty(1001);
        for (double& value : empty) {
            const unsigned long long start = ticks();
            value = static_cast<double>(ticks() - start);
        }
        return quantile(empty, 0.5);
    }();
    return result;
}

// Every method is timed in rounds. A shared machine can be slow for some seconds, which would spoil
// everything that is measured in one go. This way it spoils a round or two of every method, and the
// median over the rounds ignores them.
constexpr int rounds = 5;
constexpr double round_seconds = 0.03;
constexpr double warm_up_seconds = 0.01;

// Times `call(index)` for every index below `calls`.
struct Timer {
    std::size_t calls;
    std::size_t prices_per_call;
    std::function<void(std::size_t)> call;
    std::vector<double> times{};    // of all calls, per price, in nanoseconds
    std::vector<double> medians{};  // of every round

    void run_round() {
        auto start = std::chrono::steady_clock::now();
        std::size_t index = 0;
        do {
            call(index);
        } while (++index < calls && seconds_since(start) < warm_up_seconds);

        const double scale = nanoseconds_per_tick() / static_cast<double>(prices_per_call);
        std::vector<double> pass(calls);
        std::vector<double> round;
        start = std::chrono::steady_clock::now();
        do {
            for (index = 0; index < calls; ++index) {
                const unsigned long long before = ticks();
                call(index);
                const auto passed = static_cast<double>(ticks() - before);
                pass[index] = std::max(passed - clock_ticks(), 0.0) * scale;
            }
            round.insert(round.end(), pass.begin(), pass.end());
        } while (seconds_since(start) < round_seconds);
        times.insert(times.end(), round.begin(), round.end());
        medians.push_back(quantile(round, 0.5));
    }
};

// How many contracts can be timed in a round. Slow methods are still timed on five.
constexpr std::size_t fewest_contracts = 5;
[[nodiscard]] std::size_t affordable(const double seconds_per_price, const std::size_t available) {
    return static_cast<std::size_t>(
        std::clamp(round_seconds / seconds_per_price,
                   static_cast<double>(std::min(fewest_contracts, available)),
                   static_cast<double>(available)));
}

constexpr std::size_t batch_size = 256;

struct Timers {
    Timer one;
    std::optional<Timer> batch;  // none for a method that is too slow

    void run_round() {
        one.run_round();
        if (batch) {
            batch->run_round();
        }
    }
};

// `count` contracts spread over the whole list.
[[nodiscard]] std::vector<Contract> spread(const std::vector<Contract>& contracts,
                                           const std::size_t count) {
    std::vector<Contract> chosen;
    for (std::size_t index = 0; index < count; ++index) {
        chosen.push_back(contracts[index * contracts.size() / count]);
    }
    return chosen;
}

template <class Result>
[[nodiscard]] Timers make_timers(
    const std::vector<Contract>& contracts,
    const std::function<void(std::span<const Contract>, Result*)>& method) {
    std::vector<Result> results(batch_size);

    // A first look, to see how many contracts can be timed. The median ignores an interruption.
    std::vector<double> seconds;
    for (const Contract& contract :
         spread(contracts, std::min(fewest_contracts, contracts.size()))) {
        const auto start = std::chrono::steady_clock::now();
        method({&contract, 1U}, results.data());
        seconds.push_back(seconds_since(start));
    }
    const std::size_t count = affordable(quantile(seconds, 0.5), contracts.size());

    std::vector<Contract> chosen = spread(contracts, count);
    Timers timers{
        {count, 1U,
         [=](const std::size_t index) mutable { method({&chosen[index], 1U}, results.data()); }},
        std::nullopt};
    if (count == contracts.size() || count >= batch_size) {
        // A list that is too short for one batch starts again from the front.
        for (std::size_t index = 0; chosen.size() < batch_size; ++index) {
            chosen.push_back(chosen[index]);
        }
        timers.batch =
            Timer{chosen.size() / batch_size, batch_size, [=](const std::size_t index) mutable {
                      method({&chosen[index * batch_size], batch_size}, results.data());
                  }};
    }
    return timers;
}

// --- Report --------------------------------------------------------------------------------------

// The median time per price in nanoseconds, the range of the medians of the rounds, and the 95th
// percentile over all calls. For batches that is a percentile of their averages.
[[nodiscard]] std::string to_json(const char* const name, const Timer* const timer) {
    char text[200];
    if (timer == nullptr) {
        std::snprintf(text, sizeof(text), "\"%s\": null", name);
        return text;
    }
    const auto [lowest, highest] =
        std::minmax_element(timer->medians.begin(), timer->medians.end());
    std::snprintf(text, sizeof(text),
                  "\"%s\": {\"median\": %.5g, \"lowest\": %.5g, \"highest\": %.5g, \"p95\": %.5g}",
                  name, quantile(timer->medians, 0.5), *lowest, *highest,
                  quantile(timer->times, 0.95));
    return text;
}

[[nodiscard]] std::string cpu_model() {
    std::ifstream stream("/proc/cpuinfo");
    for (std::string line; std::getline(stream, line);) {
        if (line.starts_with("model name")) {
            return line.substr(line.find(':') + 2U);
        }
    }
    return "unknown";
}

void print_name(const Method& method) {
    std::printf("{\"method\": \"%s\", \"setting\": \"%s\", ", method.name.c_str(),
                method.setting.c_str());
}

void report_errors(const std::vector<Method>& methods, const std::vector<Contract>& contracts) {
    std::vector<Greeks> reference(contracts.size());
    dp::fast::AloPricer(dp::fast::alo_reference).greeks(contracts, reference.data());
    for (const Method& method : methods) {
        std::vector<Contract> priced;
        std::vector<Greeks> expected;
        for (std::size_t index = 0; index < contracts.size(); ++index) {
            if (method.covers(contracts[index])) {
                priced.push_back(contracts[index]);
                expected.push_back(reference[index]);
            }
        }
        std::vector<Greeks> greeks(priced.size());
        if (method.one_by_one) {
            on_all_cores(priced.size(), [&](const std::size_t index) {
                method.greeks({&priced[index], 1U}, &greeks[index]);
            });
        } else {
            method.greeks(priced, greeks.data());
        }
        print_name(method);
        std::printf("\"priced\": %zu, %s}\n", priced.size(),
                    error_summaries(priced, greeks, expected).c_str());
        std::fflush(stdout);
    }
}

void report_times(const std::vector<Method>& methods, const std::vector<Contract>& contracts) {
    cpu_set_t cores;
    CPU_ZERO(&cores);
    CPU_SET(static_cast<std::size_t>(sched_getcpu()), &cores);
    if (sched_setaffinity(0, sizeof(cores), &cores) != 0) {
        throw std::runtime_error("cannot stay on one core");
    }
    std::vector<std::array<Timers, 2>> timers;
    for (const Method& method : methods) {
        timers.push_back({make_timers<double>(contracts, method.prices),
                          make_timers<Greeks>(contracts, method.greeks)});
    }
    for (int round = 0; round < rounds; ++round) {
        for (auto& [price, both] : timers) {
            price.run_round();
            both.run_round();
        }
    }
    for (std::size_t index = 0; index < methods.size(); ++index) {
        const auto& [price, both] = timers[index];
        print_name(methods[index]);
        std::printf("\"timed\": %zu, \"timed_with_greeks\": %zu, %s, %s, %s, %s", price.one.calls,
                    both.one.calls, to_json("one_price_ns", &price.one).c_str(),
                    to_json("one_with_greeks_ns", &both.one).c_str(),
                    to_json("batch_price_ns", price.batch ? &*price.batch : nullptr).c_str(),
                    to_json("batch_with_greeks_ns", both.batch ? &*both.batch : nullptr).c_str());
        std::printf(", \"setup_seconds\": %.4g, \"bytes\": %zu}\n", methods[index].setup_seconds,
                    methods[index].bytes);
    }
}

void run(const std::string& path, const bool times) {
    // Treat denormal numbers as zero for every method.
    const dp::fast::FlushDenormals flush;
    const std::vector<Contract> contracts = dp::fast::read_contracts(path).contracts;
    std::printf(
        "{\"contracts\": %zu, \"batch\": %zu, \"rounds\": %d, \"cpu\": \"%s\", "
        "\"compiler\": \"GCC %s\", \"flags\": \"%s\"}\n",
        contracts.size(), batch_size, rounds, cpu_model().c_str(), __VERSION__, DP_FAST_FLAGS);
    if (times) {
        report_times(all_methods(), contracts);
    } else {
        report_errors(all_methods(), contracts);
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const std::string mode = count == 3 ? arguments[2] : "";
    if (mode != "--errors" && mode != "--times") {
        std::cerr << "usage: dp_benchmark contracts.csv --errors|--times\n";
        return 2;
    }
    try {
        run(arguments[1], mode == "--times");
    } catch (const std::exception& error) {
        std::cerr << "dp_benchmark: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
