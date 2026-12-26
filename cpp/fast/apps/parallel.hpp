#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "dp/fast/math.hpp"

// Calls `action(index)` for every index below `count`, on every core. If a call throws, the work
// stops and the exception is thrown again here.
template <class Action>
void on_all_cores(const std::size_t count, const Action action) {
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::mutex mutex;
    {
        std::vector<std::jthread> threads;
        for (unsigned int left = std::max(1U, std::thread::hardware_concurrency()); left > 0U;
             --left) {
            threads.emplace_back([&] {
                const dp::fast::FlushDenormals flush;
                try {
                    for (std::size_t index = next++; index < count; index = next++) {
                        action(index);
                    }
                } catch (...) {
                    const std::scoped_lock lock(mutex);
                    failure = std::current_exception();
                    next = count;
                }
            });
        }
    }  // Every thread has finished here.
    if (failure) {
        std::rethrow_exception(failure);
    }
}
