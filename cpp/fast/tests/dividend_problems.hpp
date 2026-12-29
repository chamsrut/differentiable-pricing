#pragma once

#include <cstddef>
#include <fstream>
#include <istream>
#include <string>

#include "../apps/dividend_rows.hpp"
#include "../src/dividend_single.hpp"

// Random problems like those of gates 1 and 2 of task 10C, but none of them. One in `corners` lies
// at a corner of the range.
[[nodiscard]] inline DividendRequest random_problems(const std::size_t corners) {
    std::ifstream file(std::string(DP_FAST_DATA) + "/../tests/dividend_labels.txt");
    DividendRequest request = read_request(file, {}, [](const std::string&, std::istream& stream) {
        std::size_t count = 0;
        stream >> count;
        for (int unused = 0; count > 0U; --count) {
            stream >> unused;
        }
        return true;
    });
    request.seed = 77;
    request.corners = corners;
    return request;
}

[[nodiscard]] inline dp::fast::ExpiryTerms terms_of(const dp::fast::DividendProblem& problem) {
    return {problem.rate, problem.yield, problem.maturity, problem.dividends};
}
