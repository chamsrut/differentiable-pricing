// Prices random puts on stocks with cash dividends with the formula of the pricer and the exact
// exercise boundary (gate 2 of task 10C).
//
// scripts/check_american_dividend_formula.py runs this program and judges the results. Standard
// input holds the request, one setting per line, for the same problems as
// dp_compare_dividend_labels. Each line of the output is one JSON object. The first one says
// whether this build uses AVX-512. Every other one is a problem, one of its spots, and the prices
// of the formula and of the solver at its finest setting. If a put may be exercised today, it gets
// one more spot, near today's boundary. For a spot at which it is exercised, there is no price of
// the formula. Runs on every core.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dividend_rows.hpp"
#include "dp/fast/dividend_put.hpp"
#include "exact_boundary.hpp"
#include "parallel.hpp"

namespace {

using dp::fast::DividendPut;

[[nodiscard]] std::string check(const DividendRequest& request, const std::uint64_t row) {
    const DividendSample sample = sample_row(request, row);
    const DividendPut solution(sample.problem, dp::fast::dividend_put_reference);
    if (!solution.converged()) {
        throw std::runtime_error("no accurate boundary for row " + std::to_string(row));
    }
    std::vector<double> spots = sample.spots;
    const std::optional<double> near = spot_near_boundary(
        request.range, sample.problem, solution.log_boundary(0, first_date(sample.problem)),
        RowRandom(request.seed, near_boundary_partition + request.partition, row));
    if (near) {
        spots.push_back(*near);
    }

    std::string text;
    for (std::size_t place = 0; place < spots.size(); ++place) {
        const double spot = spots[place];
        std::vector<double> prices{solution.at(spot).price};
        if (!solution.exercised(spot)) {
            prices.push_back(price_with_exact_boundary(sample.problem, solution, spot));
        }
        text += start_of_line(request, row, sample, spot) +
                ", \"near_boundary\": " + (place < sample.spots.size() ? "false" : "true") +
                ", \"reference_and_formula\": " + numbers(prices) + "}\n";
    }
    return text;
}

void run() {
    const DividendRequest request =
        read_request(std::cin, {}, [](const std::string&, std::istream&) { return false; });
#if defined(DP_FAST_AVX512)
    const std::string about = "{\"avx512\": true}\n";
#else
    const std::string about = "{\"avx512\": false}\n";
#endif
    std::vector<std::string> lines(request.rows + 1U, about);
    on_all_cores(request.rows, [&](const std::size_t index) {
        lines[index + 1U] = check(request, request.first_row + index);
    });
    write_lines(lines);
}

}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception& error) {
        std::cerr << "dp_check_dividend_formula: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
