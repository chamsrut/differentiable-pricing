#pragma once

#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dp/fast/simd.hpp"
#include "errors.hpp"
#include "methods.hpp"

// Times many pricers on one core, in turn, for the programs that compare them.

[[nodiscard]] inline unsigned long long ticks() {
    _mm_lfence();
    const unsigned long long now = __rdtsc();
    _mm_lfence();
    return now;
}

[[nodiscard]] inline double nanoseconds_per_tick() {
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
[[nodiscard]] inline double clock_ticks() {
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
struct TimingPlan {
    int rounds{5};
    double round_seconds{0.03};
    double warm_up_seconds{0.01};
    // A faster method prices the whole list in every round, so that a table that is larger than the
    // caches has to be read from memory.
    double seconds_for_whole_list{1e-5};
    bool one{true};    // one contract per call
    bool batch{true};  // 256 contracts per call
};

using ContractList = std::shared_ptr<const std::vector<dp::fast::Contract>>;

// Times `call(index)` for every index below `calls`.
struct Timer {
    std::size_t calls;
    std::size_t prices_per_call;
    std::function<void(std::size_t)> call;
    std::vector<float> times{};     // of all calls, per price, in nanoseconds
    std::vector<double> medians{};  // of every round

    void run_round(const TimingPlan& plan) {
        auto start = std::chrono::steady_clock::now();
        std::size_t index = 0;
        do {
            call(index);
        } while (++index < calls && seconds_since(start) < plan.warm_up_seconds);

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
        } while (seconds_since(start) < plan.round_seconds);
        times.insert(times.end(), round.begin(), round.end());
        medians.push_back(quantile(round, 0.5));
    }
};

// How many contracts can be timed in a round. Slow methods are still timed on five.
inline constexpr std::size_t fewest_contracts = 5;
[[nodiscard]] inline std::size_t affordable(const double seconds_per_price,
                                            const std::size_t available, const TimingPlan& plan) {
    if (seconds_per_price < plan.seconds_for_whole_list) {
        return available;
    }
    return static_cast<std::size_t>(
        std::clamp(plan.round_seconds / seconds_per_price,
                   static_cast<double>(std::min(fewest_contracts, available)),
                   static_cast<double>(available)));
}

inline constexpr std::size_t batch_size = 256;

struct Timers {
    std::size_t contracts;
    std::optional<Timer> one;
    std::optional<Timer> batch;  // none for a method that is too slow

    void run_round(const TimingPlan& plan) {
        if (one) {
            one->run_round(plan);
        }
        if (batch) {
            batch->run_round(plan);
        }
    }
};

// `count` contracts spread over the whole list.
[[nodiscard]] inline ContractList spread(const ContractList& contracts, const std::size_t count) {
    if (count == contracts->size()) {
        return contracts;
    }
    std::vector<dp::fast::Contract> chosen;
    for (std::size_t index = 0; index < count; ++index) {
        chosen.push_back((*contracts)[index * contracts->size() / count]);
    }
    return std::make_shared<const std::vector<dp::fast::Contract>>(std::move(chosen));
}

template <class Result>
[[nodiscard]] Timers make_timers(
    const ContractList& contracts,
    const std::function<void(std::span<const dp::fast::Contract>, Result*)>& method,
    const TimingPlan& plan) {
    std::vector<Result> results(batch_size);

    // A first look, to see how many contracts can be timed. The first pass fills the caches, and
    // the median ignores an interruption.
    const ContractList few = spread(contracts, std::min(fewest_contracts, contracts->size()));
    std::vector<double> seconds(few->size());
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t index = 0; index < few->size(); ++index) {
            const auto start = std::chrono::steady_clock::now();
            method({few->data() + index, 1U}, results.data());
            seconds[index] = seconds_since(start);
        }
    }
    const std::size_t count = affordable(quantile(seconds, 0.5), contracts->size(), plan);
    const ContractList chosen = spread(contracts, count);

    Timers timers{count, std::nullopt, std::nullopt};
    if (plan.one) {
        timers.one = Timer{count, 1U, [=](const std::size_t index) mutable {
                               method({chosen->data() + index, 1U}, results.data());
                           }};
    }
    if (plan.batch && (count == contracts->size() || count >= batch_size)) {
        ContractList batches = chosen;
        if (count < batch_size) {
            // A list that is too short for one batch starts again from the front.
            std::vector<dp::fast::Contract> longer = *chosen;
            for (std::size_t index = 0; longer.size() < batch_size; ++index) {
                longer.push_back(longer[index]);
            }
            batches = std::make_shared<const std::vector<dp::fast::Contract>>(std::move(longer));
        }
        timers.batch =
            Timer{batches->size() / batch_size, batch_size, [=](const std::size_t index) mutable {
                      method({batches->data() + index * batch_size, batch_size}, results.data());
                  }};
    }
    return timers;
}

// Keeps the calling thread on a core for as long as this object lives.
class StayOnCore {
   public:
    explicit StayOnCore(const int core) {
        cpu_set_t cores;
        CPU_ZERO(&cores);
        CPU_SET(static_cast<std::size_t>(core), &cores);
        if (sched_getaffinity(0, sizeof(before_), &before_) != 0 ||
            sched_setaffinity(0, sizeof(cores), &cores) != 0) {
            throw std::runtime_error("cannot stay on one core");
        }
    }
    StayOnCore(const StayOnCore&) = delete;
    StayOnCore& operator=(const StayOnCore&) = delete;
    ~StayOnCore() { sched_setaffinity(0, sizeof(before_), &before_); }

   private:
    cpu_set_t before_{};
};

// --- Report --------------------------------------------------------------------------------------

// The median time per price in nanoseconds, the range of the medians of the rounds, and the 95th
// percentile over all calls. For batches that is a percentile of their averages.
[[nodiscard]] inline std::string to_json(const char* const name,
                                         const std::optional<Timer>& timer) {
    char text[200];
    if (!timer) {
        std::snprintf(text, sizeof(text), "\"%s\": null", name);
        return text;
    }
    const auto [lowest, highest] =
        std::minmax_element(timer->medians.begin(), timer->medians.end());
    std::snprintf(text, sizeof(text),
                  "\"%s\": {\"median\": %.5g, \"lowest\": %.5g, \"highest\": %.5g, \"p95\": %.5g}",
                  name, quantile(timer->medians, 0.5), *lowest, *highest,
                  quantile({timer->times.begin(), timer->times.end()}, 0.95));
    return text;
}

[[nodiscard]] inline std::string cpu_model() {
    std::ifstream stream("/proc/cpuinfo");
    for (std::string line; std::getline(stream, line);) {
        if (line.starts_with("model name")) {
            return line.substr(line.find(':') + 2U);
        }
    }
    return "unknown";
}

inline void print_name(const Method& method) {
    std::printf("{\"method\": \"%s\", \"setting\": \"%s\", ", method.name.c_str(),
                method.setting.c_str());
}

// Times every method on the contracts that it covers: first the price, then with delta and vega.
[[nodiscard]] inline std::vector<std::array<Timers, 2>> time_methods(
    const std::vector<Method>& methods, const ContractList& contracts, const TimingPlan& plan) {
    const StayOnCore here(sched_getcpu());
    std::vector<std::array<Timers, 2>> timers;
    for (const Method& method : methods) {
        std::vector<dp::fast::Contract> covered;
        std::copy_if(contracts->begin(), contracts->end(), std::back_inserter(covered),
                     method.covers);
        const ContractList list =
            method.any_contract || covered.size() == contracts->size()
                ? contracts
                : std::make_shared<const std::vector<dp::fast::Contract>>(std::move(covered));
        if (list->empty()) {
            throw std::invalid_argument(method.name + " " + method.setting + " covers no contract");
        }
        timers.push_back({make_timers<double>(list, method.prices, plan),
                          make_timers<dp::fast::Greeks>(list, method.greeks, plan)});
    }
    for (int round = 0; round < plan.rounds; ++round) {
        for (auto& [price, both] : timers) {
            price.run_round(plan);
            both.run_round(plan);
        }
    }
    return timers;
}

// Prints one JSON object for each method.
inline void report_times(const std::vector<Method>& methods, const ContractList& contracts,
                         const TimingPlan& plan) {
    const std::vector<std::array<Timers, 2>> timers = time_methods(methods, contracts, plan);
    for (std::size_t index = 0; index < methods.size(); ++index) {
        const auto& [price, both] = timers[index];
        print_name(methods[index]);
        std::printf("\"timed\": %zu, \"timed_with_greeks\": %zu, %s, %s, %s, %s", price.contracts,
                    both.contracts, to_json("one_price_ns", price.one).c_str(),
                    to_json("one_with_greeks_ns", both.one).c_str(),
                    to_json("batch_price_ns", price.batch).c_str(),
                    to_json("batch_with_greeks_ns", both.batch).c_str());
        std::printf(", \"setup_seconds\": %.4g, \"bytes\": %zu}\n", methods[index].setup_seconds,
                    methods[index].bytes);
    }
}
