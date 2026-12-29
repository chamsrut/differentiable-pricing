// Writes the problems and labels of one part of the dataset for stocks with cash dividends to
// standard output (task 10C).
//
// scripts/generate_american_dividend_dataset.py runs this program once per part, and it uses every
// core. Standard input holds the request, one setting per line. With --build, it prints how it was
// compiled instead. Every row of the output is a list of doubles, in the order of `write_row`. The
// output is the same on every x86-64 machine with AVX2.
//
// Labels of puts come from the integral equations, and those of calls from the PDE.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dividend_changes.hpp"
#include "dividend_rows.hpp"
#include "dp/fast/dividend_put.hpp"
#include "parallel.hpp"

namespace {

static_assert(dp::fast::portable, "link dp_fast_portable, or files differ between machines");

using dp::fast::AllGreeks;
using dp::fast::DividendProblem;
using dp::fast::DividendPut;

constexpr std::size_t most_dividends = 14;
constexpr double nothing = std::numeric_limits<double>::quiet_NaN();

struct Settings {
    std::size_t spots;
    // The partitions that are not for training also have the other Greeks, a spot near the boundary
    // for each put that may be exercised today, and a call.
    bool everything;
    int call_grid;                       // intervals of the PDE in the log of the spot
    std::optional<DividendRange> inner;  // the problems lie outside it
};

// If a problem cannot be priced accurately, another one takes its place. Its random numbers are
// those of a partition that does not exist.
constexpr std::uint64_t replacement_partition = 2000;
constexpr std::uint64_t most_replacements = 20;

void add(std::vector<double>& row, const std::vector<AllGreeks>& values, double AllGreeks::*greek) {
    for (const AllGreeks& value : values) {
        row.push_back(value.*greek);
    }
}
void add(std::vector<double>& row, const AllGreeks& values) {
    row.insert(row.end(),
               {values.price, values.delta, values.gamma, values.vega, values.theta, values.rho});
}

[[nodiscard]] DividendPut solve(const DividendProblem& problem) {
    DividendPut solution(problem, dp::fast::dividend_put_labels);
    if (!solution.converged()) {
        throw std::runtime_error("no accurate boundary");
    }
    return solution;
}

// Rate, yield, volatility, time to expiry, and number of dividends; dates and amounts of the
// dividends, filled up with zeros; stratum; how many problems were replaced here; spots, prices,
// and deltas. With `everything`, there follow gamma, vega, theta, and rho at each spot; a spot near
// the boundary with its six values; and the six values of a call at the first spot.
[[nodiscard]] std::vector<double> write_row(const DividendRequest& request,
                                            const Settings& settings, const std::uint64_t number,
                                            const DividendSample& sample,
                                            const std::uint64_t replaced) {
    const DividendProblem& problem = sample.problem;
    const DividendPut solution = solve(problem);
    std::vector<double> row{problem.rate, problem.yield, problem.volatility, problem.maturity,
                            static_cast<double>(problem.dividends.size())};
    std::vector<double> dates(most_dividends);
    std::vector<double> amounts(most_dividends);
    for (std::size_t index = 0; index < problem.dividends.size(); ++index) {
        dates.at(index) = problem.dividends[index].ex_time;
        amounts.at(index) = problem.dividends[index].amount;
    }
    row.insert(row.end(), dates.begin(), dates.end());
    row.insert(row.end(), amounts.begin(), amounts.end());
    row.insert(row.end(), {static_cast<double>(sample.stratum), static_cast<double>(replaced)});

    row.insert(row.end(), sample.spots.begin(), sample.spots.end());
    if (!settings.everything) {
        std::vector<double> deltas;
        for (const double spot : sample.spots) {
            const DividendPut::Values values = solution.at(spot);
            row.push_back(values.price);
            deltas.push_back(values.delta);
        }
        row.insert(row.end(), deltas.begin(), deltas.end());
        return row;
    }

    std::vector<double> spots = sample.spots;
    const std::optional<double> near = spot_near_boundary(
        request.range, problem, solution.log_boundary(0, first_date(problem)),
        RowRandom(request.seed, near_boundary_partition + request.partition, number));
    if (near) {
        spots.push_back(*near);
    }
    std::vector<AllGreeks> labels =
        dividend_put_greeks(problem, spots, dp::fast::dividend_put_labels);
    AllGreeks near_labels{nothing, nothing, nothing, nothing, nothing, nothing};
    if (near) {
        near_labels = labels.back();
        labels.pop_back();
    }
    for (double AllGreeks::*const greek : {&AllGreeks::price, &AllGreeks::delta, &AllGreeks::gamma,
                                           &AllGreeks::vega, &AllGreeks::theta, &AllGreeks::rho}) {
        add(row, labels, greek);
    }
    row.push_back(near.value_or(nothing));
    add(row, near_labels);
    add(row, call_greeks(problem, sample.spots.front(), settings.call_grid));
    return row;
}

[[nodiscard]] std::vector<double> generate(const DividendRequest& request, const Settings& settings,
                                           const std::uint64_t number) {
    for (std::uint64_t replaced = 0; replaced <= most_replacements; ++replaced) {
        const DividendSample drawn = sample(
            request.strata, request.range, settings.spots,
            RowRandom(request.seed, replacement_partition * replaced + request.partition, number),
            settings.inner);
        try {
            return write_row(request, settings, number, drawn, replaced);
        } catch (const std::runtime_error&) {
            continue;
        }
    }
    throw std::runtime_error("no problem can be priced for row " + std::to_string(number));
}

void run() {
    Settings settings{};
    const DividendRequest request =
        read_request(std::cin, {"spots", "everything", "call_grid"},
                     [&](const std::string& name, std::istream& stream) {
                         if (name == "spots") {
                             stream >> settings.spots;
                         } else if (name == "everything") {
                             stream >> settings.everything;
                         } else if (name == "call_grid") {
                             stream >> settings.call_grid;
                         } else if (name == "outside") {
                             stream >> settings.inner.emplace();
                         } else {
                             return false;
                         }
                         return true;
                     });
    if (settings.spots == 0U || request.corners > 0U) {
        throw std::runtime_error("a dataset needs spots, and it has no corners");
    }
    std::vector<std::vector<double>> rows(request.rows);
    on_all_cores(request.rows, [&](const std::size_t index) {
        rows[index] = generate(request, settings, request.first_row + index);
    });
    for (const std::vector<double>& row : rows) {
        if (std::fwrite(row.data(), sizeof(double), row.size(), stdout) != row.size()) {
            throw std::runtime_error("cannot write the output");
        }
    }
    if (std::fflush(stdout) != 0) {
        throw std::runtime_error("cannot write the output");
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count == 2 && std::string(arguments[1]) == "--build") {
        std::cout << "GCC " << __VERSION__ << ", " << DP_FAST_FLAGS << '\n';
        return 0;
    }
    try {
        run();
    } catch (const std::exception& error) {
        std::cerr << "dp_generate_dividends: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
