// The rules for prices along a line (gate 6 of task 10C).

#include <cmath>
#include <limits>
#include <vector>

#include "../apps/price_lines.hpp"
#include "check.hpp"

namespace {

constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr double infinite = std::numeric_limits<double>::infinity();

[[nodiscard]] double largest_fall(const std::vector<double>& prices) {
    double largest = 0.0;
    for (const double fall : falls(prices)) {
        largest = larger(largest, fall);
    }
    return largest;
}

void a_fall_is_measured_from_the_lowest_price_behind_it() {
    expect_near(largest_fall({1.0, 1.5, 2.0}), 0.0, 0.0, "prices that rise");
    expect_near(largest_fall({1.0, 3.0, 2.5, 1.5, 4.0}), 1.5, 0.0, "a fall over several steps");
    const std::vector<double> each = falls({1.0, 3.0, 2.5, 1.5, 4.0});
    expect_near(each[2], 1.0, 0.0, "the fall from a place in between");
    expect_near(each[4], 0.0, 0.0, "the last place");
}

// Otherwise a pricer that returns no number would pass.
void a_missing_price_is_never_lost() {
    expect_true(std::isnan(larger(1.0, missing)), "missing behind a number");
    expect_true(std::isnan(larger(missing, 1.0)), "missing before a number");
    expect_near(larger(1.0, 2.0), 2.0, 0.0, "the second number");
    expect_near(larger(2.0, 1.0), 2.0, 0.0, "the first number");
    for (const std::vector<double>& prices :
         {std::vector{1.0, missing, 2.0}, {missing, 1.0, 2.0}, {1.0, 2.0, missing}}) {
        expect_true(std::isnan(largest_fall(prices)), "a line with a missing price");
    }
    expect_true(!(largest_fall({1.0, infinite, 2.0}) < 1e300), "an infinite price");
    expect_true(!(largest_fall({1.0, 2.0, -infinite}) < 1e300), "a price of minus infinity");
}

void a_convex_line_lies_on_its_hull() {
    const std::vector<double> places{0.0, 1.0, 2.0, 4.0};
    for (const double each : above_chords(places, {4.0, 1.0, 0.0, 4.0})) {
        expect_near(each, 0.0, 0.0, "a convex line");
    }
    const std::vector<double> above = above_chords(places, {0.0, 3.0, 2.0, 4.0});
    expect_near(above[1], 2.0, 1e-15, "the place above the line between both ends");
    expect_near(above[2], 0.0, 1e-15, "the place on that line");
}

}  // namespace

int main() {
    return run_tests({
        {"a_fall_is_measured_from_the_lowest_price_behind_it",
         a_fall_is_measured_from_the_lowest_price_behind_it},
        {"a_missing_price_is_never_lost", a_missing_price_is_never_lost},
        {"a_convex_line_lies_on_its_hull", a_convex_line_lies_on_its_hull},
    });
}
