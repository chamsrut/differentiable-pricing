#pragma once

#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "dp/fast/math.hpp"
#include "timing.hpp"

// Measures how much all cores get done together.

// The cores that this process may use.
[[nodiscard]] inline std::vector<int> available_cores() {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        throw std::runtime_error("cannot see which cores there are");
    }
    std::vector<int> cores;
    for (int core = 0; core < CPU_SETSIZE; ++core) {
        if (CPU_ISSET(static_cast<std::size_t>(core), &set)) {
            cores.push_back(core);
        }
    }
    return cores;
}

using Call = std::function<void()>;

// How often per second these cores together finish each of `count` calls. Every core has a thread,
// and `prepare(index)` gives the thread with this index its own version of the calls. All threads
// make the same call again and again, and then the next one. Each result is the median over rounds
// of this many seconds, and one round has all calls.
template <class Prepare>
[[nodiscard]] std::vector<double> calls_per_second(const std::vector<int>& cores,
                                                   const std::size_t count, const int rounds,
                                                   const double seconds, const Prepare& prepare) {
    const std::size_t turns = static_cast<std::size_t>(rounds) * count;
    std::vector<std::vector<double>> found(count);
    std::vector<double> rates(cores.size());
    std::atomic<bool> stop{false};
    std::barrier together(static_cast<std::ptrdiff_t>(cores.size() + 1U));
    {
        std::vector<std::jthread> threads;
        for (std::size_t index = 0; index < cores.size(); ++index) {
            threads.emplace_back([&, index] {
                const StayOnCore here(cores[index]);
                const dp::fast::FlushDenormals flush;
                const std::vector<Call> calls = prepare(index);
                for (std::size_t turn = 0; turn < turns; ++turn) {
                    const Call& call = calls.at(turn % count);
                    call();  // This one fills the caches.
                    together.arrive_and_wait();
                    const auto start = std::chrono::steady_clock::now();
                    std::size_t finished = 0;
                    do {
                        call();
                        ++finished;
                    } while (!stop.load(std::memory_order_relaxed));
                    rates[index] = static_cast<double>(finished) / seconds_since(start);
                    together.arrive_and_wait();
                }
            });
        }
        for (std::size_t turn = 0; turn < turns; ++turn) {
            stop = false;
            together.arrive_and_wait();
            std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
            stop = true;
            together.arrive_and_wait();
            found[turn % count].push_back(std::accumulate(rates.begin(), rates.end(), 0.0));
        }
    }
    std::vector<double> medians;
    for (const std::vector<double>& values : found) {
        medians.push_back(quantile(values, 0.5));
    }
    return medians;
}

// Prices the next batch, and starts again at the end of the list.
template <class Result, class Price>
[[nodiscard]] Call next_batch(const Price& price,
                              const std::span<const dp::fast::Contract> contracts,
                              const std::size_t first) {
    return [price, contracts, batch = first, results = std::vector<Result>(batch_size)]() mutable {
        price(contracts.subspan(batch * batch_size, batch_size), results.data());
        batch = (batch + 1U) % (contracts.size() / batch_size);
    };
}

// How many prices per second all cores manage together with each method, in batches: first without,
// then with delta and vega. Every thread makes its own pricers, because they keep working memory.
// The threads share the contracts, and each of them starts somewhere else in the list.
[[nodiscard]] inline std::vector<std::array<double, 2>> prices_per_second(
    const std::vector<MethodMaker>& makers, const std::span<const dp::fast::Contract> contracts,
    const int rounds, const double seconds) {
    const std::vector<int> cores = available_cores();
    const std::size_t batches = contracts.size() / batch_size;
    if (rounds < 1 || batches == 0) {
        throw std::invalid_argument("it needs a round and a batch");
    }
    for (const MethodMaker& maker : makers) {
        if (!std::ranges::all_of(contracts, maker.make().covers)) {
            throw std::invalid_argument(maker.name + " does not cover every contract");
        }
    }
    const auto prepare = [&](const std::size_t thread) {
        const std::size_t first = thread * batches / cores.size();
        std::vector<Call> calls;
        for (const MethodMaker& maker : makers) {
            const Method method = maker.make();
            calls.push_back(next_batch<double>(method.prices, contracts, first));
            calls.push_back(next_batch<dp::fast::Greeks>(method.greeks, contracts, first));
        }
        return calls;
    };
    const std::vector<double> calls =
        calls_per_second(cores, 2 * makers.size(), rounds, seconds, prepare);
    std::vector<std::array<double, 2>> found;
    for (std::size_t index = 0; index < calls.size(); index += 2) {
        constexpr auto contracts_per_call = static_cast<double>(batch_size);
        found.push_back(
            {calls[index] * contracts_per_call, calls[index + 1U] * contracts_per_call});
    }
    return found;
}
