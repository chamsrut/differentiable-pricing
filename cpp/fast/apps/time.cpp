// Times many methods on one core, in turn (task 10B).
//
//     dp_time ROUNDS SECONDS CALLS METHOD SETTING [METHOD SETTING]... < contracts
//
// CALLS is "one" for one contract per call, "batch" for 256 contracts per call, or "both". Each
// round takes at least SECONDS for every method and kind of call. The names of the methods are in
// methods.hpp, and rows.hpp describes the input. Each line of output is one JSON object: first the
// machine, then one per method. Nothing else should be running.

#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "methods.hpp"
#include "rows.hpp"
#include "timing.hpp"

namespace {

void run(const std::vector<std::string>& arguments) {
    TimingPlan plan;
    plan.rounds = std::stoi(arguments[0]);
    plan.round_seconds = std::stod(arguments[1]);
    plan.warm_up_seconds = std::min(plan.warm_up_seconds, plan.round_seconds);
    plan.one = arguments[2] != "batch";
    plan.batch = arguments[2] != "one";
    if (plan.rounds < 1 || (plan.one && plan.batch && arguments[2] != "both")) {
        throw std::invalid_argument("cannot read the first three arguments");
    }

    const StayOnCore here(sched_getcpu());  // from the start, so that the memory is close to it
    const dp::fast::FlushDenormals flush;
    const auto contracts = std::make_shared<const std::vector<dp::fast::Contract>>(read_rows());
    if (contracts->empty()) {
        throw std::invalid_argument("there are no contracts");
    }
    std::vector<Method> methods;
    for (std::size_t index = 3; index < arguments.size(); index += 2) {
        methods.push_back(find_method(arguments[index], arguments[index + 1U]).make());
    }
    std::printf(
        "{\"contracts\": %zu, \"batch\": %zu, \"rounds\": %d, \"cpu\": \"%s\", "
        "\"compiler\": \"GCC %s\", \"flags\": \"%s\"}\n",
        contracts->size(), batch_size, plan.rounds, cpu_model().c_str(), __VERSION__,
        DP_FAST_FLAGS);
    report_times(methods, contracts, plan);
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count < 6 || count % 2 != 0) {
        std::cerr << "usage: dp_time ROUNDS SECONDS one|batch|both METHOD SETTING "
                     "[METHOD SETTING]... < contracts\n";
        return 2;
    }
    try {
        run({arguments + 1, arguments + count});
    } catch (const std::exception& error) {
        std::cerr << "dp_time: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
