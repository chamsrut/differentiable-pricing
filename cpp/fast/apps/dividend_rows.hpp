#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dividend_sampling.hpp"

// What the programs of task 10C read and write.

// Random problems. Standard input holds them, one setting per line.
struct DividendRequest {
    std::uint64_t seed;
    std::uint64_t partition;
    std::uint64_t first_row;
    std::size_t rows;
    std::size_t corners;  // of so many rows, the first is at a corner of the range; 0 for none
    DividendRange range;
    std::vector<DividendStratum> strata;
};

// `other(name, stream)` reads a setting that only this program has. It returns false for a name
// that it does not know. The settings in `needed` have to be there, like those that every program
// has.
template <class Other>
[[nodiscard]] inline DividendRequest read_request(std::istream& stream,
                                                  std::vector<std::string> needed,
                                                  const Other& other) {
    DividendRequest request{};
    std::vector<std::string> found;
    for (std::string name; stream >> name;) {
        if (name == "seed") {
            stream >> request.seed;
        } else if (name == "partition") {
            stream >> request.partition;
        } else if (name == "first_row") {
            stream >> request.first_row;
        } else if (name == "rows") {
            stream >> request.rows;
        } else if (name == "corners") {
            stream >> request.corners;
        } else if (name == "range") {
            stream >> request.range;
        } else if (name == "stratum") {
            stream >> request.strata.emplace_back();
        } else if (!other(name, stream)) {
            throw std::runtime_error("unknown setting: " + name);
        }
        if (!stream) {
            throw std::runtime_error("cannot read the value of " + name);
        }
        if (name != "stratum" && std::ranges::find(found, name) != found.end()) {
            throw std::runtime_error("the request has two values for " + name);
        }
        found.push_back(name);
    }
    needed.insert(needed.end(),
                  {"seed", "partition", "first_row", "rows", "corners", "range", "stratum"});
    for (const std::string& name : needed) {
        if (std::ranges::find(found, name) == found.end()) {
            throw std::runtime_error("the request has no value for " + name);
        }
    }
    return request;
}

[[nodiscard]] inline bool at_corner(const DividendRequest& request, const std::uint64_t row) {
    return request.corners > 0U && row % request.corners == 0U;
}
// A problem with two spots.
[[nodiscard]] inline DividendSample sample_row(const DividendRequest& request,
                                               const std::uint64_t row) {
    const RowRandom random(request.seed, request.partition, row);
    return at_corner(request, row)
               ? sample_corner({1.0 / 12.0, 0.25, 0.5, 1.0}, request.range, random)
               : sample(request.strata, request.range, 2U, random);
}

// What is not finite gets the name that Python's JSON reader knows.
[[nodiscard]] inline std::string numbers(const std::vector<double>& values) {
    std::string text = "[";
    for (const double value : values) {
        char number[32];
        std::snprintf(number, sizeof(number), "%.17g", value);
        text += text.size() > 1U ? ", " : "";
        text += std::isfinite(value) ? number
                : std::isnan(value)  ? "NaN"
                : value > 0.0        ? "Infinity"
                                     : "-Infinity";
    }
    return text + "]";
}
// The beginning of a JSON object: a problem and one of its spots.
[[nodiscard]] inline std::string start_of_line(const DividendRequest& request,
                                               const std::uint64_t row,
                                               const DividendSample& sample, const double spot) {
    const dp::fast::DividendProblem& problem = sample.problem;
    std::vector<double> dividends;
    for (const auto& [date, amount] : problem.dividends) {
        dividends.insert(dividends.end(), {date, amount});
    }
    return "{\"row\": " + std::to_string(row) + ", \"stratum\": " +
           (at_corner(request, row) ? "\"corner\"" : std::to_string(sample.stratum)) +
           ", \"rate_yield_volatility_maturity\": " +
           numbers({problem.rate, problem.yield, problem.volatility, problem.maturity}) +
           ", \"dividends\": " + numbers(dividends) + ", \"spot\": " + numbers({spot});
}

inline void write_lines(const std::vector<std::string>& lines) {
    for (const std::string& line : lines) {
        std::fputs(line.c_str(), stdout);
    }
    if (std::fflush(stdout) != 0 || std::ferror(stdout) != 0) {
        throw std::runtime_error("cannot write the output");
    }
}
