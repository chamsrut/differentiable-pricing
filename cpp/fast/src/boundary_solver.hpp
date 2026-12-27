#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "dp/fast/boundary.hpp"
#include "shared_curve.hpp"
#include "single.hpp"
#include "unit_put.hpp"

// Two ways to find an exercise boundary: the QD+ approximation, and ALO's iterations. Both are
// written once for single and double precision, and both return ln(strike / boundary) in standard
// deviations of the whole life, which is called the gap.
namespace dp::fast {

// QD+ as in unit_put.hpp, for one put at a whole vector of times. What does not depend on the time
// is computed once.
template <class V>
class FirstGuess {
   public:
    // `root` is the square root of the time left as a share of the life, and `per_root` its
    // inverse.
    FirstGuess(const Scaled& put, const V root, const V per_root)
        : per_life_deviation_(real(put.per_deviation)),
          rate_(real(put.rate)),
          yield_(real(put.yield)),
          deviation_(root * real(put.deviation)),
          per_deviation_(per_root * per_life_deviation_),
          per_time_(per_root * per_root),
          drift_(root * real((put.rate - put.yield) * put.per_deviation)) {
        const V time = root * root;
        rate_discount_ = exponential(time * -rate_);
        yield_discount_ = exponential(time * -yield_);
        const double per_variance = put.per_deviation * put.per_deviation;
        const double half = 1.0 - 2.0 * (put.rate - put.yield) * per_variance;

        // rate / (1 - rate_discount), which tends to 1 / time for a rate of zero.
        constexpr Real small = std::is_same_v<Real, float> ? Real(0.3) : Real(0.01);
        const V z = time * rate_;
        const V square = z * z;
        const V series = 1.0 + z * 0.5 + square * (real(1.0 / 12.0) - square * real(1.0 / 720.0));
        const V accrual = (z > small ? z * reciprocal(1.0 - rate_discount_) : series) * per_time_;

        const V squared_root = real(half * half) + accrual * real(8.0 * per_variance);
        const V inverse = reciprocal_root(squared_root);
        const V slope = accrual * accrual * real(2.0 * per_variance) * inverse;
        const V exponent = (real(half) - squared_root * inverse) * 0.5;
        alpha_ = inverse * real(-2.0 * per_variance);
        beta_ = alpha_ * rate_discount_ * (accrual - slope * inverse) - exponent;

        // The boundary falls from its value at expiry towards that of a put without expiry.
        const double perpetual =
            (half - square_root(half * half + 8.0 * put.rate * per_variance)) * 0.5;
        const double lowest = perpetual / (perpetual - 1.0);
        const double highest = boundary_at_expiry(put.rate, put.yield);
        const double range = highest - lowest;
        start_ = real(lowest) +
                 real(range) * exponential(root * real(-2.0 * put.deviation * highest / range));
    }

    // The gaps after this many Halley steps from a closed-form start.
    [[nodiscard]] V gaps(const int steps) const {
        V spot = start_;
        for (int step = 0; step < steps; ++step) {
            const V d1 = logarithm(spot) * per_deviation_ + drift_ + deviation_ * 0.5;
            const V d2 = d1 - deviation_;
            const auto [tail, raw_density] = normal(V{} - d1);
            const V exercised = rate_discount_ * normal(V{} - d2).cdf;
            const V held = yield_discount_ * tail;
            const V density = yield_discount_ * raw_density;
            const V gain = 1.0 - spot - exercised + spot * held;
            const V theta =
                rate_ * exercised - spot * (yield_ * held + deviation_ * 0.5 * per_time_ * density);
            const V value = (1.0 - held) * spot - beta_ * gain + alpha_ * theta;
            const V charm = density * per_time_ * (d2 * 0.5 - drift_) - yield_ * held;
            const V first =
                (1.0 - held) * (1.0 + beta_) + density * per_deviation_ + alpha_ * charm;
            const V colour = yield_ + per_time_ * (drift_ * d1 + (1.0 - d1 * d2) * 0.5);
            const V second = density * per_deviation_ * reciprocal(spot) *
                             (1.0 - d1 * per_deviation_ + beta_ + alpha_ * colour);
            spot = maximum(spot - value * first * reciprocal(first * first - value * second * 0.5),
                           spot * real(0.05));
        }
        return logarithm(spot) * -per_life_deviation_;
    }

   private:
    using Real = Element<V>;
    [[nodiscard]] static constexpr Real real(const double value) {
        return static_cast<Real>(value);
    }

    Real per_life_deviation_;
    Real rate_;
    Real yield_;
    V deviation_;
    V per_deviation_;
    V per_time_;
    V drift_;
    V rate_discount_;
    V yield_discount_;
    V alpha_;
    V beta_;
    V start_;
};

// ALO's fixed-point iterations, as in alo.hpp. The number of nodes and of points per boundary
// equation are fixed at compile time, and all nodes are solved side by side. This is about as fast
// as the method gets on one core.
template <class V, int Nodes, int EquationPoints>
class AloBoundary final : public BoundarySource {
   public:
    // `left` holds the square roots of the time left at which the boundary is wanted.
    AloBoundary(const int iterations, const std::span<const double> left, const Start start)
        : iterations_(iterations),
          moments_(left.size()),
          shared_curve_(start == Start::shared_curve) {
        if (start == Start::expiry || (shared_curve_ && !std::is_same_v<V, Vs>)) {
            throw std::invalid_argument("these iterations cannot start there");
        }
        for (std::size_t index = 0; index < width; ++index) {
            const std::size_t node = index % stride;
            const double root = node < Nodes ? node_root(node + 1U) : 1.0;
            node_root_[index] = static_cast<Real>(root);
            node_per_root_[index] = static_cast<Real>(1.0 / root);
            node_log_root_[index] = static_cast<Real>(logarithm(root));
        }
        const GaussLegendre rule = gauss_legendre(EquationPoints);
        for (std::size_t index = 0; index < size; ++index) {
            const std::size_t node = index % stride;
            const std::size_t point = index / stride;
            const double end = node < Nodes ? node_root(node + 1U) : 1.0;
            const double angle = std::numbers::pi / 4.0 * (1.0 + rule.nodes[point]);
            root_[index] = static_cast<Real>(end * sine(angle));
            per_root_[index] = static_cast<Real>(1.0 / (end * sine(angle)));
            weight_[index] =
                static_cast<Real>(node < Nodes ? rule.weights[point] * std::numbers::pi / 2.0 *
                                                     sine(angle) * cosine(angle) * end * end
                                               : 0.0);
            const auto values = basis(end * cosine(angle));
            for (std::size_t each = 0; each < Nodes; ++each) {
                basis_[each][index] = static_cast<Real>(values[each]);
            }
        }
        if (moments_ > most_moments) {
            throw std::invalid_argument("too many moments for one boundary");
        }
        for (std::size_t moment = 0; moment < moments_; ++moment) {
            const auto values = basis(left[moment]);
            for (std::size_t each = 0; each < Nodes; ++each) {
                price_basis_[each][moment] = static_cast<Real>(values[each]);
            }
        }
    }

    [[nodiscard]] int points() const override { return static_cast<int>(moments_) - 1; }

    void find(const Scaled& put, double* const gaps) const override {
        const Real rate = static_cast<Real>(put.rate);
        const Real yield = static_cast<Real>(put.yield);
        const Real deviation = static_cast<Real>(put.deviation);
        const Real per_deviation = static_cast<Real>(put.per_deviation);
        const Real drift = static_cast<Real>(put.drift);
        // ln(boundary at expiry / strike) in standard deviations. From here on, a gap counts from
        // the boundary at expiry.
        const Real start =
            put.yield > put.rate
                ? static_cast<Real>(logarithm(put.rate / put.yield) * put.per_deviation)
                : Real(0);

        V gap[columns];
        set_first_gaps(put, gap);
        V node_interest[columns];
        V node_dividends[columns];
        for (std::size_t column = 0; column < columns; ++column) {
            const V root = load_vector<V>(&node_root_[column * per]);
            const V time = root * root;
            gap[column] = maximum(gap[column] + start, V{});
            node_interest[column] = exponential(time * -rate);
            node_dividends[column] = exponential(time * -yield);
        }
        V interest[vectors];
        V dividends[vectors];
        for (std::size_t vector = 0; vector < vectors; ++vector) {
            const V root = load_vector<V>(&root_[vector * per]);
            const V time = root * root;
            const V weight = load_vector<V>(&weight_[vector * per]);
            interest[vector] = weight * rate * exponential(time * -rate);
            dividends[vector] = weight * yield * exponential(time * -yield);
        }

        // At the boundary, exercising is worth as much as waiting: boundary * d = n. The iteration
        // evaluates n and d on the last boundary and sets the next one to n / d. The polynomial
        // goes through the squared gaps.
        alignas(64) std::array<Real, width> squares;
        const auto store_squares = [&] {
            for (std::size_t column = 0; column < columns; ++column) {
                store_vector<V>(&squares[column * per], gap[column] * gap[column]);
            }
        };
        store_squares();
        for (int iteration = 0; iteration < iterations_; ++iteration) {
            V n[columns]{};
            V d[columns]{};
#pragma GCC unroll 8
            for (std::size_t vector = 0; vector < vectors; ++vector) {
                const std::size_t column = vector % columns;
                V square{};
#pragma GCC unroll 16
                for (std::size_t node = 0; node < Nodes; ++node) {
                    square += load_vector<V>(&basis_[node][vector * per]) * squares[node];
                }
                const V root = load_vector<V>(&root_[vector * per]);
                const V below = (root_or_zero(square) - gap[column]) *
                                    load_vector<V>(&per_root_[vector * per]) +
                                root * drift;
                n[column] += interest[vector] * normal(below).cdf;
                d[column] += dividends[vector] * normal(below + root * deviation).cdf;
            }
            for (std::size_t column = 0; column < columns; ++column) {
                if constexpr (stride < per) {
                    n[column] += swap_halves(n[column]);
                    d[column] += swap_halves(d[column]);
                }
                const V root = load_vector<V>(&node_root_[column * per]);
                const V below =
                    (start - gap[column]) * load_vector<V>(&node_per_root_[column * per]) +
                    root * drift;
                n[column] += node_interest[column] * normal(below).cdf;
                d[column] += node_dividends[column] * normal(below + root * deviation).cdf;
                // With a strongly negative yield an early iterate can make d negative. The boundary
                // then stays at its highest value for one iteration.
                const V ratio = n[column] * reciprocal(maximum(d[column], all<V>(1e-30)));
                gap[column] = maximum(start - logarithm(ratio) * per_deviation, V{});
            }
            store_squares();
        }

        alignas(64) std::array<Real, most_moments> result;  // whole vectors, so perhaps some more
        for (std::size_t moment = 0; moment < moments_; moment += per) {
            V square{};
#pragma GCC unroll 16
            for (std::size_t node = 0; node < Nodes; ++node) {
                square += load_vector<V>(&price_basis_[node][moment]) * squares[node];
            }
            store_vector<V>(&result[moment], root_or_zero(square) - start);
        }
        std::copy_n(result.begin(), moments_, gaps);
    }

   private:
    using Real = Element<V>;
    static constexpr std::size_t per = elements<V>;
    // The nodes of one point take this many places. In a wider vector, two points lie side by side.
    static constexpr std::size_t stride = Nodes <= 8 ? 8 : 16;
    static constexpr std::size_t width = std::max(stride, per);
    static constexpr std::size_t columns = width / per;
    static constexpr std::size_t size = EquationPoints * stride;
    static constexpr std::size_t vectors = size / per;
    static constexpr std::size_t most_moments = 32;
    static_assert(Nodes >= 2 && Nodes <= 16 && size % width == 0U);

    void set_first_gaps(const Scaled& put, V* const gap) const {
        const auto set = [&](const auto& gaps_at) {
            for (std::size_t column = 0; column < columns; ++column) {
                gap[column] = gaps_at(load_vector<V>(&node_root_[column * per]),
                                      load_vector<V>(&node_per_root_[column * per]), column);
            }
        };
        if constexpr (std::is_same_v<V, Vs>) {
            if (shared_curve_) {
                const SharedCurve curve(put, false);
                set([&](const V root, const V per_root, const std::size_t column) {
                    return curve.gaps(root, per_root,
                                      load_vector<V>(&node_log_root_[column * per]));
                });
                return;
            }
        }
        set([&](const V root, const V per_root, const std::size_t) {
            return FirstGuess<V>(put, root, per_root).gaps(1);
        });
    }

    [[nodiscard]] static V swap_halves(const V value) {
        alignas(64) std::array<Real, 2U * per> twice;
        store_vector<V>(twice.data(), value);
        store_vector<V>(twice.data() + per, value);
        return load_vector<V>(twice.data() + per / 2U);
    }

    // Node i of n is sin(i pi / 2n)^2, in units of the square root of the maturity. Node 0 is
    // expiry, where the boundary is known.
    [[nodiscard]] static double node_root(const std::size_t node) {
        const double root = sine(std::numbers::pi * static_cast<double>(node) / (2.0 * Nodes));
        return root * root;
    }

    // The basis polynomials of all nodes but 0 at one point, by barycentric interpolation.
    [[nodiscard]] static std::array<double, Nodes> basis(const double root) {
        std::array<double, Nodes> values{};
        double total = 0.0;
        for (std::size_t node = 0; node <= Nodes; ++node) {
            double distance = root - node_root(node);
            if (std::abs(distance) < 1e-15) {
                distance = 1e-15;  // on a node
            }
            const double end_factor = node == 0U || node == Nodes ? 0.5 : 1.0;
            const double term = (node % 2U == 0U ? end_factor : -end_factor) / distance;
            total += term;
            if (node > 0U) {
                values[node - 1U] = term;
            }
        }
        for (double& value : values) {
            value /= total;
        }
        return values;
    }

    int iterations_;
    std::size_t moments_;
    bool shared_curve_;
    alignas(64) std::array<Real, width> node_root_{};
    alignas(64) std::array<Real, width> node_per_root_{};
    alignas(64) std::array<Real, width> node_log_root_{};
    // One entry per node and point of its equation: sqrt(s), its inverse, ds, and the value of each
    // node's basis polynomial there.
    alignas(64) std::array<Real, size> root_{};
    alignas(64) std::array<Real, size> per_root_{};
    alignas(64) std::array<Real, size> weight_{};
    alignas(64) std::array<std::array<Real, size>, Nodes> basis_{};
    alignas(64) std::array<std::array<Real, most_moments>, Nodes> price_basis_{};
};

}  // namespace dp::fast
