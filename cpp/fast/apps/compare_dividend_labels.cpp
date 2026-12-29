// Prices random options on stocks with cash dividends with several methods (gate 1 of task 10C).
//
// scripts/check_american_dividend_labels.py runs this program and judges the results. Standard
// input holds the request, one setting per line. Each line of the output is one JSON object: a
// problem, one of its spots, and what every method says there. Runs on every core.
//
// The methods for puts are the solver of the labels, the same solver at its finest setting, and the
// PDE, which shares nothing with them but the model. Calls have only the PDE, on several grids.
//
// The PDE only gives a price and a delta. Its other Greeks are changes of them for shifted inputs.
// The solver is asked for the same changes, because some Greeks jump at the exercise boundary. For
// gamma, that is the change of delta for a move of the spot by 1%, as an integral of gamma.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "dividend_rows.hpp"
#include "dp/fast/dividend_put.hpp"
#include "dp/fast/pde.hpp"
#include "parallel.hpp"

namespace {

static_assert(dp::fast::portable, "link dp_fast_portable, or the labels differ from the dataset");

using dp::OptionType;
using dp::fast::AllGreeks;
using dp::fast::DividendProblem;
using dp::fast::DividendPut;
using dp::fast::PdeResult;

struct Grids {
    std::vector<int> prices;
    std::vector<int> puts;  // for the changes
    std::vector<int> calls;
};

[[nodiscard]] std::vector<int> read_numbers(std::istream& stream) {
    std::size_t count = 0;
    stream >> count;
    std::vector<int> numbers(std::min<std::size_t>(count, 10U));
    for (int& number : numbers) {
        stream >> number;
    }
    return numbers;
}

// Half of the move of the spot for gamma, relative to the spot.
constexpr double half_move = 0.005;

[[nodiscard]] DividendProblem more_volatile(const DividendProblem& problem, const double shift) {
    DividendProblem shifted = problem;
    shifted.volatility += shift;
    return shifted;
}
[[nodiscard]] DividendProblem higher_rate(const DividendProblem& problem, const double shift) {
    DividendProblem shifted = problem;
    shifted.rate += shift;
    return shifted;
}
// Time has moved on, and every date is closer.
[[nodiscard]] DividendProblem later(const DividendProblem& problem, const double shift) {
    DividendProblem shifted = problem;
    shifted.maturity -= shift;
    for (dp::CashDividend& dividend : shifted.dividends) {
        dividend.ex_time -= shift;
    }
    return shifted;
}

// Vega, theta, and rho as changes of a price for a shifted input, divided by the shift. `price`
// gets the function that shifts the problem, and the shift.
template <class Price>
void set_changes(AllGreeks& greeks, const DividendProblem& problem, const Price& price) {
    const auto change = [&](const auto shifted, const double shift) {
        return (price(shifted, shift) - price(shifted, -shift)) / (2.0 * shift);
    };
    greeks.vega = change(more_volatile, 0.01 * problem.volatility);
    greeks.theta = change(later, std::min(0.25 / 365.0, 0.1 * first_date(problem)));
    greeks.rho = change(higher_rate, 1e-4);
}

// The change of delta for a move of 1%, as the integral of gamma over the spots that are held.
[[nodiscard]] double change_of_delta(const DividendPut& solution, const DividendProblem& problem,
                                     const double spot) {
    static const dp::fast::GaussLegendre rule = dp::fast::gauss_legendre(16);
    const double boundary = std::exp(solution.log_boundary(0, first_date(problem)));
    const double high = (1.0 + half_move) * spot;
    const double low = std::clamp(boundary, (1.0 - half_move) * spot, high);
    double total = 0.0;
    for (std::size_t point = 0; point < rule.nodes.size() && low < high; ++point) {
        const double here = 0.5 * (low + high) + 0.5 * (high - low) * rule.nodes[point];
        total += 0.5 * (high - low) * rule.weights[point] * solution.at(here).gamma;
    }
    return total;
}

[[nodiscard]] std::vector<AllGreeks> label_changes(const DividendProblem& problem,
                                                   const std::vector<double>& spots) {
    const auto solve = [](const DividendProblem& shifted) {
        return DividendPut(shifted, dp::fast::dividend_put_labels);
    };
    const DividendPut solution = solve(problem);
    std::vector<AllGreeks> results;
    for (const double spot : spots) {
        const auto [price, delta, gamma, theta] = solution.at(spot);
        AllGreeks& greeks = results.emplace_back(
            AllGreeks{price, delta, change_of_delta(solution, problem, spot), 0.0, 0.0, 0.0});
        set_changes(greeks, problem, [&](const auto shifted, const double shift) {
            return solve(shifted(problem, shift)).at(spot).price;
        });
    }
    return results;
}

[[nodiscard]] PdeResult pde(const OptionType type, const DividendProblem& problem,
                            const double spot, const int space) {
    return dp::fast::pde(
        {type, {spot, 1.0, problem.maturity, problem.rate, problem.yield, problem.volatility}},
        {space, space / 2}, problem.dividends);
}

[[nodiscard]] AllGreeks pde_changes(const OptionType type, const DividendProblem& problem,
                                    const double spot, const int space) {
    const PdeResult here = pde(type, problem, spot, space);
    AllGreeks greeks{here.price, here.delta, 0.0, 0.0, 0.0, 0.0};
    greeks.gamma = pde(type, problem, (1.0 + half_move) * spot, space).delta -
                   pde(type, problem, (1.0 - half_move) * spot, space).delta;
    set_changes(greeks, problem, [&](const auto shifted, const double shift) {
        return pde(type, shifted(problem, shift), spot, space).price;
    });
    return greeks;
}

[[nodiscard]] std::string all_numbers(const AllGreeks& greeks) {
    return numbers(
        {greeks.price, greeks.delta, greeks.gamma, greeks.vega, greeks.theta, greeks.rho});
}

[[nodiscard]] std::string compare(const DividendRequest& request, const Grids& grids,
                                  const std::uint64_t row) {
    const DividendSample sample = sample_row(request, row);
    const DividendProblem& problem = sample.problem;
    const std::vector<double>& spots = sample.spots;
    const auto labels = dividend_put_greeks(problem, spots, dp::fast::dividend_put_labels);
    const auto changes = label_changes(problem, spots);
    const auto reference = dividend_put_greeks(problem, spots, dp::fast::dividend_put_reference);

    std::string text;
    for (std::size_t place = 0; place < spots.size(); ++place) {
        const double spot = spots[place];
        text += start_of_line(request, row, sample, spot) +
                ", \"labels\": " + all_numbers(labels[place]) +
                ", \"label_changes\": " + all_numbers(changes[place]) +
                ", \"reference\": " + all_numbers(reference[place]);
        for (const OptionType type : {OptionType::put, OptionType::call}) {
            const std::string name = type == OptionType::put ? "put" : "call";
            std::vector<double> prices;
            std::vector<double> mixed;
            for (const int space : grids.prices) {
                const PdeResult result = pde(type, problem, spot, space);
                prices.push_back(result.price);
                mixed.push_back(result.mixed_steps);
            }
            text += ", \"" + name + "_prices\": " + numbers(prices) + ", \"" + name +
                    "_mixed_steps\": " + numbers(mixed);
            for (const int space : type == OptionType::put ? grids.puts : grids.calls) {
                text += ", \"" + name + "_changes_" + std::to_string(space) +
                        "\": " + all_numbers(pde_changes(type, problem, spot, space));
            }
        }
        text += "}\n";
    }
    return text;
}

void run() {
    Grids grids;
    const DividendRequest request =
        read_request(std::cin, 3, [&](const std::string& name, std::istream& stream) {
            std::vector<int>* const found = name == "price_grids"  ? &grids.prices
                                            : name == "put_grids"  ? &grids.puts
                                            : name == "call_grids" ? &grids.calls
                                                                   : nullptr;
            if (found == nullptr) {
                return false;
            }
            *found = read_numbers(stream);
            return true;
        });
    std::vector<std::string> lines(request.rows);
    on_all_cores(request.rows, [&](const std::size_t index) {
        lines[index] = compare(request, grids, request.first_row + index);
    });
    write_lines(lines);
}

}  // namespace

int main() {
    try {
        run();
    } catch (const std::exception& error) {
        std::cerr << "dp_compare_dividend_labels: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
