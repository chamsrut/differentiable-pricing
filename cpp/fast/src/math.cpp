#include "dp/fast/math.hpp"

#include <numbers>
#include <stdexcept>

namespace dp::fast {
namespace {

// Taylor series, summed from the smallest term. The argument is at most pi/4.
[[nodiscard]] double small_sine(const double x) {
    const double z = x * x;
    double p = 1.0;
    for (int k = 21; k >= 3; k -= 2) {
        p = 1.0 - p * z / static_cast<double>(k * (k - 1));
    }
    return x * p;
}

[[nodiscard]] double small_cosine(const double x) {
    const double z = x * x;
    double p = 1.0;
    for (int k = 20; k >= 2; k -= 2) {
        p = 1.0 - p * z / static_cast<double>(k * (k - 1));
    }
    return p;
}

}  // namespace

double sine(const double angle) {
    constexpr double quarter = std::numbers::pi / 4.0;
    return angle <= quarter ? small_sine(angle) : small_cosine(std::numbers::pi / 2.0 - angle);
}

double cosine(const double angle) {
    constexpr double quarter = std::numbers::pi / 4.0;
    return angle <= quarter ? small_cosine(angle) : small_sine(std::numbers::pi / 2.0 - angle);
}

GaussLegendre gauss_legendre(const int count) {
    if (count < 1 || count > 1024) {
        throw std::invalid_argument("Gauss-Legendre needs between 1 and 1024 nodes");
    }
    const auto size = static_cast<std::size_t>(count);
    GaussLegendre rule{std::vector<double>(size), std::vector<double>(size)};
    for (int index = 0; index < (count + 1) / 2; ++index) {
        // Newton's method on the Legendre polynomial, started from the usual cosine guess.
        double x = cosine(std::numbers::pi * (index + 0.75) / (count + 0.5));
        double slope = 1.0;
        for (int iteration = 0; iteration < 12; ++iteration) {
            double previous = 1.0;
            double current = x;
            for (int degree = 2; degree <= count; ++degree) {
                const double next =
                    ((2.0 * degree - 1.0) * x * current - (degree - 1.0) * previous) / degree;
                previous = current;
                current = next;
            }
            slope = count * (x * current - previous) / (x * x - 1.0);
            x -= current / slope;
        }
        if (2 * index + 1 == count) {
            x = 0.0;
        }
        const double weight = 2.0 / ((1.0 - x * x) * slope * slope);
        const auto low = static_cast<std::size_t>(index);
        const std::size_t high = size - 1U - low;
        rule.nodes[low] = -x;
        rule.nodes[high] = x;
        rule.weights[low] = weight;
        rule.weights[high] = weight;
    }
    return rule;
}

}  // namespace dp::fast
