#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

// Prices along a line in the spot or in the volatility: where they move the wrong way.

// The larger number. If one of them is not a number, neither is the result.
[[nodiscard]] inline double larger(const double one, const double other) {
    return one > other || std::isnan(one) ? one : other;
}
// How far each value lies above the lowest one that follows it.
[[nodiscard]] inline std::vector<double> falls(std::vector<double> values) {
    double lowest = std::numeric_limits<double>::infinity();
    for (std::size_t point = values.size(); point-- > 0U;) {
        lowest = std::min(lowest, values[point]);
        values[point] -= lowest;
    }
    return values;
}
// How far each value lies above a straight line between two others, at most.
[[nodiscard]] inline std::vector<double> above_chords(const std::vector<double>& places,
                                                      const std::vector<double>& values) {
    std::vector<std::size_t> hull;  // the lower half of the convex hull
    for (std::size_t point = 0; point < places.size(); ++point) {
        while (hull.size() > 1U) {
            const std::size_t last = hull.back();
            const std::size_t before = hull[hull.size() - 2U];
            if ((values[point] - values[before]) * (places[last] - places[before]) >
                (values[last] - values[before]) * (places[point] - places[before])) {
                break;
            }
            hull.pop_back();
        }
        hull.push_back(point);
    }
    std::vector<double> above(places.size());
    for (std::size_t side = 1; side < hull.size(); ++side) {
        const std::size_t from = hull[side - 1U];
        const std::size_t to = hull[side];
        for (std::size_t point = from + 1U; point < to; ++point) {
            const double share = (places[point] - places[from]) / (places[to] - places[from]);
            above[point] = values[point] - (values[from] + share * (values[to] - values[from]));
        }
    }
    return above;
}
