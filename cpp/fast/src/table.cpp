#include "dp/fast/table.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "batch.hpp"
#include "dp/fast/alo.hpp"
#include "unit_put.hpp"

namespace dp::fast {
namespace {

// Accurate to about 1e-8, far below any interpolation error.
constexpr AloSettings source{12, 8, 16, 32};

// Every axis but the first is even in asinh(x / scale). Prices change fastest where these inputs
// are small, and this puts most of the points there.
constexpr double scale = 0.05;

template <class V>
[[nodiscard]] V compress(const V value) {
    const V x = value * (1.0 / scale);
    return logarithm(x + square_root(x * x + 1.0));
}

[[nodiscard]] double expand(const double coordinate) {
    return 0.5 * scale * (exponential(coordinate) - exponential(-coordinate));
}

[[nodiscard]] double coordinate(const Axis& axis, const int index) {
    return axis.low + (axis.high - axis.low) * index / (axis.points - 1);
}

template <class V>
[[nodiscard]] std::array<V, 4> coordinates(const V log_spot, const V maturity, const V rate,
                                           const V yield, const V volatility) {
    const V deviation = volatility * square_root(maturity);
    const V per_deviation = 1.0 / deviation;
    return {log_spot * per_deviation, compress(rate * maturity * per_deviation),
            compress((rate - yield) * maturity * per_deviation), compress(deviation)};
}

// Counted in points from the start of the axis.
[[nodiscard]] double position(const Axis& axis, const double value) {
    return (value - axis.low) / (axis.high - axis.low) * (axis.points - 1);
}

// False also if the position is not a number. The ends may be missed by rounding.
[[nodiscard]] bool is_inside(const Axis& axis, const double position) {
    return position >= -1e-9 && position <= axis.points - 1 + 1e-9;
}

struct Stencil {
    std::size_t first;              // of four neighbouring points
    std::array<double, 4> weights;  // of the cubic through them
};

[[nodiscard]] Stencil stencil(const Axis& axis, const double value) {
    const double place = position(axis, value);
    if (!is_inside(axis, place)) {
        throw std::invalid_argument("a contract is outside the axes of the table");
    }
    const double first = std::clamp(std::floor(place) - 1.0, 0.0, axis.points - 4.0);
    const double a = place - first;
    const double b = a - 1.0;
    const double c = a - 2.0;
    const double d = a - 3.0;
    return {static_cast<std::size_t>(first),
            {b * c * d * (-1.0 / 6.0), a * c * d * 0.5, a * b * d * -0.5, a * b * c * (1.0 / 6.0)}};
}

}  // namespace

PriceTable::PriceTable(const std::array<Axis, 4>& axes) : axes_(axes) {
    if (!(axes[1].low >= 0.0 && axes[3].low > 0.0)) {
        throw std::invalid_argument("the table needs rates from zero and a positive volatility");
    }
    std::size_t size = 1;
    for (std::size_t index = 0; index < axes_.size(); ++index) {
        Axis& axis = axes_[index];
        if (axis.points < 4 || !(axis.high > axis.low)) {
            throw std::invalid_argument("each axis needs at least four points and a range");
        }
        if (index > 0) {
            axis.low = compress(axis.low);
            axis.high = compress(axis.high);
        }
        size *= static_cast<std::size_t>(axis.points);
    }
    premiums_.resize(size);

    // Every point with the same rate, yield, and volatility shares one exercise boundary.
    AloPricer pricer(source);
    const auto strikes = static_cast<std::size_t>(axes_[0].points);
    std::vector<Contract> chain(strikes);
    std::vector<double> prices(strikes);
    double* next = premiums_.data();
    for (int v = 0; v < axes_[3].points; ++v) {
        const double deviation = expand(coordinate(axes_[3], v));
        for (int r = 0; r < axes_[1].points; ++r) {
            const double rate = std::max(expand(coordinate(axes_[1], r)), 0.0) * deviation;
            for (int d = 0; d < axes_[2].points; ++d) {
                const double yield = rate - expand(coordinate(axes_[2], d)) * deviation;
                for (std::size_t index = 0; index < strikes; ++index) {
                    const double moneyness = coordinate(axes_[0], static_cast<int>(index));
                    chain[index] = {
                        dp::OptionType::put,
                        {exponential(moneyness * deviation), 1.0, 1.0, rate, yield, deviation}};
                }
                pricer.price(chain, prices.data());
                for (std::size_t index = 0; index < strikes; ++index) {
                    *next++ = (prices[index] - european(unit_put(chain[index])).price) / deviation;
                }
            }
        }
    }
}

double PriceTable::premium(const std::array<double, 4>& point) const {
    using V4 __attribute__((vector_size(32))) = double;
    const Stencil z = stencil(axes_[0], point[0]);
    const Stencil r = stencil(axes_[1], point[1]);
    const Stencil d = stencil(axes_[2], point[2]);
    const Stencil v = stencil(axes_[3], point[3]);
    const auto row = static_cast<std::size_t>(axes_[0].points);
    const std::size_t plane = row * static_cast<std::size_t>(axes_[2].points);
    const std::size_t block = plane * static_cast<std::size_t>(axes_[1].points);
    const double* const corner =
        premiums_.data() + v.first * block + r.first * plane + d.first * row + z.first;
    V4 total{};
    for (std::size_t i = 0; i < 4; ++i) {
        V4 block_sum{};
        for (std::size_t j = 0; j < 4; ++j) {
            const double* const start = corner + i * block + j * plane;
            V4 plane_sum{};
            for (std::size_t k = 0; k < 4; ++k) {
                V4 values;
                std::memcpy(&values, start + k * row, sizeof(values));
                plane_sum += values * d.weights[k];
            }
            block_sum += plane_sum * r.weights[j];
        }
        total += block_sum * v.weights[i];
    }
    return total[0] * z.weights[0] + total[1] * z.weights[1] + total[2] * z.weights[2] +
           total[3] * z.weights[3];
}

bool PriceTable::covers(const Contract& contract) const {
    const UnitPut put = unit_put(contract);
    const auto point =
        coordinates(logarithm(put.spot), put.maturity, put.rate, put.yield, put.volatility);
    bool inside = true;
    for (std::size_t index = 0; index < axes_.size(); ++index) {
        inside = inside && is_inside(axes_[index], position(axes_[index], point[index]));
    }
    return inside || !may_exercise_early(put);
}

void PriceTable::price(const std::span<const Contract> contracts, double* const prices) const {
    price_batch(contracts, prices,
                [this]<class V>(const V log_spot, V, const V maturity, const V rate, const V yield,
                                const V volatility, const V held, const auto can_exercise) {
                    const V deviation = volatility * square_root(maturity);
                    const auto point = coordinates(log_spot, maturity, rate, yield, volatility);
                    if constexpr (width<V> == 1) {
                        return held + deviation * premium(point);
                    } else {
                        V found{};
                        for (int lane = 0; lane < width<V>; ++lane) {
                            if (can_exercise[lane]) {
                                found[lane] = premium({point[0][lane], point[1][lane],
                                                       point[2][lane], point[3][lane]});
                            }
                        }
                        return held + deviation * found;
                    }
                });
}

}  // namespace dp::fast
