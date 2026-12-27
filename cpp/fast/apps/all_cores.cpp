// Measures how many prices per second all cores manage together (task 10B).
//
//     dp_all_cores ROUNDS SECONDS METHOD SETTING [METHOD SETTING]... < contracts
//
// Every core has a thread with its own pricers, and all threads use the same method at the same
// time, in batches of 256. The methods take turns. The result is the median over rounds of this
// many seconds. The names of the methods are in methods.hpp, and rows.hpp describes the input. Each
// line of output is one JSON object. Nothing else should be running.

#include "all_cores.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "methods.hpp"
#include "rows.hpp"

namespace {

void run(const std::vector<std::string>& arguments) {
    const int rounds = std::stoi(arguments[0]);
    const double seconds = std::stod(arguments[1]);
    const dp::fast::FlushDenormals flush;
    const std::vector<dp::fast::Contract> contracts = read_rows();
    std::vector<MethodMaker> makers;
    for (std::size_t index = 2; index < arguments.size(); index += 2) {
        makers.push_back(find_method(arguments[index], arguments[index + 1U]));
    }
    const auto found = prices_per_second(makers, contracts, rounds, seconds);
    for (std::size_t index = 0; index < makers.size(); ++index) {
        std::printf(
            "{\"method\": \"%s\", \"setting\": \"%s\", \"prices_per_second\": %.5g, "
            "\"prices_with_greeks_per_second\": %.5g}\n",
            makers[index].name.c_str(), makers[index].setting.c_str(), found[index][0],
            found[index][1]);
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count < 5 || count % 2 == 0) {
        std::cerr << "usage: dp_all_cores ROUNDS SECONDS METHOD SETTING [METHOD SETTING]... "
                     "< contracts\n";
        return 2;
    }
    try {
        run({arguments + 1, arguments + count});
    } catch (const std::exception& error) {
        std::cerr << "dp_all_cores: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
