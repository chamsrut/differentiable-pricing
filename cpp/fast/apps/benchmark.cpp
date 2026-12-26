// Measures the error or the time of every American pricer on one list of contracts.
//
//     dp_benchmark contracts.csv --errors   on all cores, against ALO at its most accurate setting
//     dp_benchmark contracts.csv --times    on one core, so nothing else should be running
//
// Each line of output is one JSON object: first the machine, then one per method and setting. Every
// method has its error measured on every contract of the list, except that the table leaves out
// contracts outside its axes.

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "dp/fast/alo.hpp"
#include "dp/fast/contract_file.hpp"
#include "errors.hpp"
#include "methods.hpp"
#include "parallel.hpp"
#include "timing.hpp"

namespace {

using dp::fast::Contract;
using dp::fast::Greeks;

[[nodiscard]] std::vector<Method> all_methods() {
    std::vector<Method> methods;
    for (const MethodMaker& maker : baseline_methods()) {
        methods.push_back(maker.make());
    }
    return methods;
}

// --- Report --------------------------------------------------------------------------------------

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

void run(const std::string& path, const bool times) {
    // Treat denormal numbers as zero for every method.
    const dp::fast::FlushDenormals flush;
    const std::vector<Contract> contracts = dp::fast::read_contracts(path).contracts;
    std::printf(
        "{\"contracts\": %zu, \"batch\": %zu, \"rounds\": %d, \"cpu\": \"%s\", "
        "\"compiler\": \"GCC %s\", \"flags\": \"%s\"}\n",
        contracts.size(), batch_size, TimingPlan{}.rounds, cpu_model().c_str(), __VERSION__,
        DP_FAST_FLAGS);
    if (times) {
        report_times(all_methods(), std::make_shared<const std::vector<Contract>>(contracts), {});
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
