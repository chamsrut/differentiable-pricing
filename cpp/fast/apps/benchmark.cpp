// Measures the error and the time of every American pricer on one list of contracts.
//
//     dp_benchmark contracts.csv            errors and times
//     dp_benchmark contracts.csv --errors   errors only
//
// Everything runs in this process, on one core, on the same contracts. Each line of output is one
// JSON object: first the machine, then one per method and setting. Errors are against ALO at its
// most accurate setting.

#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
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
    std::size_t stride{1};  // Slow methods run on every stride-th contract only.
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

// Delta and vega from four more prices, for methods that only return a price. The changes are 5% of
// a standard deviation in log-spot and 1% of the volatility.
[[nodiscard]] WithGreeks bumped(const Prices& prices) {
    return [prices](const std::span<const Contract> contracts, Greeks* const results) {
        constexpr std::size_t copies = 5;
        thread_local std::vector<Contract> moved;
        thread_local std::vector<double> values;
        moved.clear();
        values.resize(copies * contracts.size());
        for (const Contract& contract : contracts) {
            const double spot =
                0.05 * contract.input.volatility * std::sqrt(contract.input.maturity);
            moved.insert(moved.end(), copies, contract);
            Contract* const copy = moved.data() + moved.size() - copies;
            copy[1].input.spot *= 1.0 + spot;
            copy[2].input.spot *= 1.0 - spot;
            copy[3].input.volatility *= 1.01;
            copy[4].input.volatility *= 0.99;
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

// The project's own engines, unchanged and with the settings the project accepted for them. They
// return a price only, so delta and vega are bumped like for every other such method.
[[nodiscard]] double existing_tree(const Contract& contract, const int steps) {
    const auto price = [&](const int count) {
        return dp::crr_price_only({contract.type, dp::ExerciseStyle::american, contract.input,
                                   static_cast<std::size_t>(count)})
            .price;
    };
    return 0.5 * (price(steps) + price(steps + 1));
}

[[nodiscard]] double existing_pde(const Contract& contract, const std::size_t space) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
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
    return dp::finite_difference_price(request,
                                       {space, space / 2U, 4.0 * strike, 2, 1e-11, 1.2, 200'000})
        .price;
}

[[nodiscard]] double seconds_since(const std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

[[nodiscard]] std::vector<Method> all_methods() {
    std::vector<Method> methods;
    const auto add = [&](Method method) {
        if (!method.greeks) {
            method.greeks = bumped(method.prices);
        }
        methods.push_back(std::move(method));
    };

    for (const auto& [steps, stride] : {std::pair{64, 1U}, {256, 4U}, {512, 10U}, {1024, 20U}}) {
        const Prices prices = each(
            [steps = steps](const Contract& contract) { return existing_tree(contract, steps); });
        add({"Existing tree", std::to_string(steps), prices, {}, stride});
    }
    for (const auto& [space, stride] :
         {std::pair{50U, 10U}, {100U, 10U}, {200U, 40U}, {400U, 100U}}) {
        const Prices prices = each(
            [space = space](const Contract& contract) { return existing_pde(contract, space); });
        add({"Existing PDE",
             std::to_string(space) + "x" + std::to_string(space / 2U),
             prices,
             {},
             stride});
    }
    for (const auto& [steps, stride] :
         {std::pair{16, 1U}, {64, 1U}, {256, 1U}, {1024, 1U}, {4096, 4U}}) {
        add({"Vectorized tree", std::to_string(steps),
             each([steps = steps](const Contract& contract) {
                 return dp::fast::averaged_tree(contract, steps);
             }),
             each_with_greeks([steps = steps](const Contract& contract) {
                 return dp::fast::averaged_tree_greeks(contract, steps);
             }),
             stride});
    }
    for (const int steps : {32, 64, 128, 256, 512, 1024, 2048}) {
        add({"Extrapolated tree", std::to_string(steps), each([steps](const Contract& contract) {
                 return dp::fast::extrapolated_tree(contract, steps);
             }),
             each_with_greeks([steps](const Contract& contract) {
                 return dp::fast::extrapolated_tree_greeks(contract, steps);
             })});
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
             settings.space > 400 ? 4U : 1U});
    }
    for (const dp::fast::AloSettings& settings : {dp::fast::AloSettings{2, 1, 8, 8},
                                                  {3, 1, 8, 8},
                                                  {4, 1, 8, 8},
                                                  {5, 2, 8, 16},
                                                  {6, 3, 8, 16},
                                                  {7, 4, 8, 16},
                                                  {8, 5, 8, 24},
                                                  {12, 8, 16, 32},
                                                  {16, 10, 16, 48}}) {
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
             1U, seconds_since(start)});
    }
    add({"European floor", "-", dp::fast::european_floor, {}});
    add({"Bjerksund-Stensland", "-", dp::fast::bjerksund_stensland, {}});
    add({"QD+", "-", dp::fast::qd_plus, {}});
    for (const auto& points : {std::array{31, 10, 20, 8}, std::array{41, 12, 24, 12},
                               std::array{61, 16, 32, 16}, std::array{81, 28, 56, 20}}) {
        const auto start = std::chrono::steady_clock::now();
        const auto table = std::make_shared<dp::fast::PriceTable>(std::array{
            dp::fast::Axis{-5.0, 5.0, points[0]}, dp::fast::Axis{0.0, 2.3, points[1]},
            dp::fast::Axis{-2.3, 2.3, points[2]}, dp::fast::Axis{0.004, 1.15, points[3]}});
        add({"Interpolation table",
             std::to_string(points[0]) + "x" + std::to_string(points[1]) + "x" +
                 std::to_string(points[2]) + "x" + std::to_string(points[3]),
             [table](const std::span<const Contract> contracts, double* const prices) {
                 table->price(contracts, prices);
             },
             {},
             1U,
             seconds_since(start),
             table->bytes()});
    }
    return methods;
}

// --- Times ---------------------------------------------------------------------------------------

struct Time {
    double median;   // of the medians of all runs, per price, in nanoseconds
    double lowest;   // median of any run
    double highest;  // median of any run
    double p95;      // over all calls of all runs
    int runs;
};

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

constexpr int fewest_runs = 5;
constexpr double enough_seconds = 0.15;

// How many contracts can be timed in the fewest runs without taking much longer than that. Slow
// methods are still timed on five.
[[nodiscard]] std::size_t affordable(const double seconds_per_price, const std::size_t available) {
    const double count = enough_seconds / (fewest_runs * seconds_per_price);
    return static_cast<std::size_t>(std::clamp(count, std::min(5.0, static_cast<double>(available)),
                                               static_cast<double>(available)));
}

// Times `call(index)` for every index, after an untimed pass, again and again.
[[nodiscard]] Time measure(const std::size_t calls, const std::size_t prices_per_call,
                           const std::function<void(std::size_t)>& call) {
    const double scale = nanoseconds_per_tick() / static_cast<double>(prices_per_call);
    for (std::size_t index = 0; index < calls; ++index) {
        call(index);
    }
    std::vector<double> all;
    std::vector<double> medians;
    const auto start = std::chrono::steady_clock::now();
    while (medians.size() < fewest_runs || seconds_since(start) < enough_seconds) {
        std::vector<double> run(calls);
        for (std::size_t index = 0; index < calls; ++index) {
            const unsigned long long before = ticks();
            call(index);
            run[index] =
                std::max(static_cast<double>(ticks() - before) - clock_ticks(), 0.0) * scale;
        }
        all.insert(all.end(), run.begin(), run.end());
        medians.push_back(quantile(run, 0.5));
    }
    const auto [lowest, highest] = std::minmax_element(medians.begin(), medians.end());
    Time time{0.0, *lowest, *highest, quantile(all, 0.95), static_cast<int>(medians.size())};
    time.median = quantile(medians, 0.5);
    return time;
}

struct Times {
    Time one;
    Time batch;
    std::size_t batch_size;
};

// Times one price at a time and batches of 256. The contracts are spread over the whole list. A
// method too slow for a batch prices one contract at a time anyway, so its time is the same.
template <class Result>
[[nodiscard]] Times time_method(
    const std::vector<Contract>& contracts, const double seconds_per_price,
    const std::function<void(std::span<const Contract>, Result*)>& method) {
    constexpr std::size_t batch = 256;
    const std::size_t count = affordable(seconds_per_price, contracts.size());
    std::vector<Contract> chosen;
    for (std::size_t index = 0; index < count; ++index) {
        chosen.push_back(contracts[index * contracts.size() / count]);
    }
    std::vector<Result> results(std::max(count, batch));
    const Time one = measure(
        count, 1U, [&](const std::size_t index) { method({&chosen[index], 1U}, &results[index]); });
    if (count < batch && count < contracts.size()) {
        return {one, one, 1U};
    }
    // A list that is too short for one batch starts again from the front.
    for (std::size_t index = 0; chosen.size() < batch; ++index) {
        chosen.push_back(chosen[index]);
    }
    return {one,
            measure(chosen.size() / batch, batch,
                    [&](const std::size_t index) {
                        method({&chosen[index * batch], batch}, results.data());
                    }),
            batch};
}

// --- Report --------------------------------------------------------------------------------------

[[nodiscard]] std::string to_json(const char* const name, const Time& time) {
    char text[200];
    std::snprintf(text, sizeof(text),
                  "\"%s\": {\"median\": %.5g, \"lowest\": %.5g, \"highest\": %.5g, \"p95\": %.5g, "
                  "\"runs\": %d}",
                  name, time.median, time.lowest, time.highest, time.p95, time.runs);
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

void run(const std::string& path, const bool with_times) {
    // Stay on one core, and treat denormal numbers as zero for every method.
    cpu_set_t cores;
    CPU_ZERO(&cores);
    CPU_SET(static_cast<std::size_t>(sched_getcpu()), &cores);
    if (sched_setaffinity(0, sizeof(cores), &cores) != 0) {
        throw std::runtime_error("cannot stay on one core");
    }
    const dp::fast::FlushDenormals flush;

    const std::vector<Contract> contracts = dp::fast::read_contracts(path).contracts;
    std::vector<Greeks> reference(contracts.size());
    dp::fast::AloPricer(dp::fast::alo_reference).greeks(contracts, reference.data());
    std::printf(
        "{\"contracts\": %zu, \"cpu\": \"%s\", \"compiler\": \"GCC %s\", \"flags\": \"%s\"}\n",
        contracts.size(), cpu_model().c_str(), __VERSION__, DP_FAST_FLAGS);

    for (const Method& method : all_methods()) {
        std::vector<Contract> priced;
        std::vector<Greeks> expected;
        for (std::size_t index = 0; index < contracts.size(); index += method.stride) {
            priced.push_back(contracts[index]);
            expected.push_back(reference[index]);
        }
        std::vector<double> prices(priced.size());
        std::vector<Greeks> greeks(priced.size());
        const auto count = static_cast<double>(priced.size());
        auto start = std::chrono::steady_clock::now();
        method.prices(priced, prices.data());
        const double price_seconds = seconds_since(start) / count;
        start = std::chrono::steady_clock::now();
        method.greeks(priced, greeks.data());
        const double greeks_seconds = seconds_since(start) / count;
        for (std::size_t index = 0; index < priced.size(); ++index) {
            greeks[index].price = prices[index];
        }
        std::printf("{\"method\": \"%s\", \"setting\": \"%s\", \"priced\": %zu, %s",
                    method.name.c_str(), method.setting.c_str(), priced.size(),
                    error_summaries(priced, greeks, expected).c_str());

        if (with_times) {
            const Times price = time_method<double>(priced, price_seconds, method.prices);
            const Times both = time_method<Greeks>(priced, greeks_seconds, method.greeks);
            std::printf(", %s, %s, %s, %s", to_json("one_price_ns", price.one).c_str(),
                        to_json("one_with_greeks_ns", both.one).c_str(),
                        to_json("batch_price_ns", price.batch).c_str(),
                        to_json("batch_with_greeks_ns", both.batch).c_str());
            std::printf(", \"batch\": %zu, \"setup_seconds\": %.4g, \"bytes\": %zu",
                        price.batch_size, method.setup_seconds, method.bytes);
        }
        std::printf("}\n");
        std::fflush(stdout);
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const bool errors_only = count == 3 && std::string(arguments[2]) == "--errors";
    if (count != 2 && !errors_only) {
        std::cerr << "usage: dp_benchmark contracts.csv [--errors]\n";
        return 2;
    }
    try {
        run(arguments[1], !errors_only);
    } catch (const std::exception& error) {
        std::cerr << "dp_benchmark: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
