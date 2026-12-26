#include "dp/fast/alo.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "unit_put.hpp"

namespace dp::fast {
namespace {

// Halley steps behind the first boundary. The iterations that follow correct what is left.
constexpr int start_steps = 1;

// Relative change of volatility behind the vega. Prices are smooth in volatility and accurate to
// about 1e-15, so a small step leaves a vega error of about 1e-9 of spot.
constexpr double volatility_step = 1e-4;

[[nodiscard]] std::size_t whole_vectors(const int count) {
    return static_cast<std::size_t>((count + lanes - 1) / lanes * lanes);
}

// Node i of n is sin(i pi / 2n)^2: Chebyshev points of [0, 1], in units of sqrt(maturity). Node 0
// is expiry, where the boundary is known, so it is left out.
[[nodiscard]] double chebyshev_node(const int index, const int nodes) {
    const double root = sine(std::numbers::pi * index / (2.0 * nodes));
    return root * root;
}

[[nodiscard]] AlignedDoubles node_roots(const AloSettings& settings) {
    if (settings.nodes < 2 || settings.nodes > 64 || settings.iterations < 0 ||
        settings.boundary_points < 1 || settings.price_points < 1) {
        throw std::invalid_argument("invalid ALO settings");
    }
    AlignedDoubles roots(whole_vectors(settings.nodes), 1.0);
    for (int node = 1; node < settings.nodes; ++node) {
        roots[static_cast<std::size_t>(node - 1)] = chebyshev_node(node, settings.nodes);
    }
    return roots;
}

}  // namespace

AloPricer::Quadrature::Quadrature(const int points, const AlignedDoubles& root_ends, const int ends,
                                  const int nodes)
    : stride(whole_vectors(points)),
      root(stride * static_cast<std::size_t>(ends), 1.0),
      per_root(root.size(), 1.0),
      weight(root.size(), 0.0),
      polynomial(root.size() * static_cast<std::size_t>(nodes), 0.0) {
    const GaussLegendre rule = gauss_legendre(points);
    std::size_t point = 0;
    for (std::size_t end = 0; end < static_cast<std::size_t>(ends); ++end) {
        point = end * stride;
        for (std::size_t index = 0; index < rule.nodes.size(); ++index, ++point) {
            const double angle = std::numbers::pi / 4.0 * (1.0 + rule.nodes[index]);
            root[point] = root_ends[end] * sine(angle);
            per_root[point] = 1.0 / root[point];
            weight[point] = rule.weights[index] * std::numbers::pi / 2.0 * sine(angle) *
                            cosine(angle) * root_ends[end] * root_ends[end];

            // Barycentric interpolation in the square root of the time left at this point. It never
            // falls on a node, except for the rounding error guarded against here.
            const double x = root_ends[end] * cosine(angle);
            double total = 0.0;
            for (int node = 0; node <= nodes; ++node) {
                double distance = x - chebyshev_node(node, nodes);
                if (std::abs(distance) < 1e-15) {
                    distance = 1e-15;
                }
                const double end_factor = node == 0 || node == nodes ? 0.5 : 1.0;
                const double term = (node % 2 == 0 ? end_factor : -end_factor) / distance;
                total += term;
                if (node > 0) {
                    polynomial[static_cast<std::size_t>(node - 1) * root.size() + point] = term;
                }
            }
            for (std::size_t node = 0; node < static_cast<std::size_t>(nodes); ++node) {
                polynomial[node * root.size() + point] /= total;
            }
        }
    }
}

AloPricer::AloPricer(const AloSettings& settings)
    : settings_(settings),
      node_stride_(whole_vectors(settings.nodes)),
      node_root_(node_roots(settings)),
      equations_(settings.boundary_points, node_root_, settings.nodes, settings.nodes),
      pricing_(settings.price_points, AlignedDoubles{1.0}, 1, settings.nodes),
      gaps_(node_stride_),
      squares_(node_stride_),
      interest_(equations_.root.size()),
      dividends_(equations_.root.size()),
      node_interest_(node_stride_),
      node_dividends_(node_stride_) {
    for (Boundary& each : boundaries_) {
        for (AlignedDoubles* const array :
             {&each.slope, &each.offset, &each.shift, &each.interest, &each.dividends}) {
            array->resize(pricing_.stride);
        }
    }
}

// The polynomial through the squared gaps, evaluated at one vector of quadrature points.
Vd AloPricer::gap(const Quadrature& quadrature, const std::size_t point) const {
    Vd square{};
    const double* basis = quadrature.polynomial.data() + point;
    for (std::size_t node = 0; node < static_cast<std::size_t>(settings_.nodes); ++node) {
        square += load(basis) * squares_[node];
        basis += quadrature.root.size();
    }
    return square_root(maximum(square, Vd{}));
}

void AloPricer::solve(Boundary& boundary) {
    const double maturity = boundary.maturity;
    const double rate = boundary.rate;
    const double yield = boundary.yield;
    const double volatility = boundary.volatility;
    const double deviation = volatility * square_root(maturity);
    const double per_deviation = 1.0 / deviation;
    const double drift = (rate - yield) * maturity * per_deviation - 0.5 * deviation;
    const double log_start = logarithm(boundary_at_expiry(rate, yield));

    const auto store_squares = [&] {
        for (std::size_t node = 0; node < node_stride_; node += lanes) {
            const Vd value = load(&gaps_[node]);
            store(&squares_[node], value * value);
        }
    };
    for (std::size_t node = 0; node < node_stride_; node += lanes) {
        const Vd root = load(&node_root_[node]);
        const Vd time = root * root * maturity;
        const QdPlus<Vd> start(constant<Vd>(rate), constant<Vd>(yield), constant<Vd>(volatility),
                               time);
        store(&gaps_[node], maximum(log_start - logarithm(start.boundary(start_steps)), Vd{}));
        store(&node_interest_[node], exponential(time * -rate));
        store(&node_dividends_[node], exponential(time * -yield));
    }
    store_squares();

    const Quadrature& points = equations_;
    for (std::size_t point = 0; point < points.root.size(); point += lanes) {
        const Vd root = load(&points.root[point]);
        const Vd time = root * root * maturity;
        const Vd weight = load(&points.weight[point]) * maturity;
        store(&interest_[point], weight * rate * exponential(time * -rate));
        store(&dividends_[point], weight * yield * exponential(time * -yield));
    }

    // At the boundary, exercising is worth as much as waiting: boundary * d = n. The iteration
    // evaluates n and d on the last boundary and sets the next one to n / d.
    alignas(64) std::array<double, 64> numerator{};
    alignas(64) std::array<double, 64> denominator{};
    for (int iteration = 0; iteration < settings_.iterations; ++iteration) {
        for (std::size_t node = 0; node < static_cast<std::size_t>(settings_.nodes); ++node) {
            Vd n{};
            Vd d{};
            for (std::size_t point = node * points.stride; point < (node + 1) * points.stride;
                 point += lanes) {
                const Vd root = load(&points.root[point]);
                const Vd below = (gap(points, point) - gaps_[node]) * per_deviation *
                                     load(&points.per_root[point]) +
                                 root * drift;
                n += load(&interest_[point]) * normal(below).cdf;
                d += load(&dividends_[point]) * normal(below + root * deviation).cdf;
            }
            numerator[node] = sum(n);
            denominator[node] = sum(d);
        }
        for (std::size_t node = 0; node < node_stride_; node += lanes) {
            const Vd root = load(&node_root_[node]);
            const Vd below = (log_start - load(&gaps_[node])) * per_deviation / root + root * drift;
            const Vd n = load(&numerator[node]) + load(&node_interest_[node]) * normal(below).cdf;
            const Vd d = load(&denominator[node]) +
                         load(&node_dividends_[node]) * normal(below + root * deviation).cdf;
            // With a strongly negative yield an early iterate can make d negative. The boundary
            // then stays at its highest value for one iteration.
            const Vd ratio = n / maximum(d, constant<Vd>(1e-300));
            store(&gaps_[node], maximum(log_start - logarithm(ratio), Vd{}));
        }
        store_squares();
    }

    boundary.log_boundary = log_start - gaps_[static_cast<std::size_t>(settings_.nodes) - 1U];
    for (std::size_t point = 0; point < pricing_.stride; point += lanes) {
        const Vd root = load(&pricing_.root[point]);
        const Vd time = root * root * maturity;
        const Vd weight = load(&pricing_.weight[point]) * maturity;
        const Vd slope = load(&pricing_.per_root[point]) * per_deviation;
        store(&boundary.slope[point], slope);
        store(&boundary.offset[point], (gap(pricing_, point) - log_start) * slope + root * drift);
        store(&boundary.shift[point], root * deviation);
        store(&boundary.interest[point], weight * rate * exponential(time * -rate));
        store(&boundary.dividends[point], weight * yield * exponential(time * -yield));
    }
}

AloPricer::PriceAndDelta AloPricer::held(const Boundary& boundary, const double spot) const {
    const double log_spot = logarithm(spot);
    Vd value{};
    Vd slope{};
    for (std::size_t point = 0; point < pricing_.stride; point += lanes) {
        const Vd steepness = load(&boundary.slope[point]);
        const Vd above = load(&boundary.offset[point]) + steepness * log_spot;
        const auto strike = normal(Vd{} - above);
        const auto stock = normal(Vd{} - above - load(&boundary.shift[point]));
        const Vd interest = load(&boundary.interest[point]);
        const Vd dividends = load(&boundary.dividends[point]) * spot;
        value += interest * strike.cdf - dividends * stock.cdf;
        slope +=
            (dividends * stock.pdf - interest * strike.pdf) * steepness - dividends * stock.cdf;
    }
    const Greeks european_put =
        european({spot, boundary.maturity, boundary.rate, boundary.yield, boundary.volatility});
    return {european_put.price + std::max(sum(value), 0.0), european_put.delta + sum(slope) / spot};
}

void AloPricer::forget_boundaries() {
    for (Boundary& kept : boundaries_) {
        kept.maturity = 0.0;
    }
}

const AloPricer::Boundary& AloPricer::boundary(const std::size_t slot, const Contract& contract,
                                               const double volatility) {
    const UnitPut put = unit_put(contract);
    const std::size_t type = contract.type == dp::OptionType::put ? 0U : 3U;
    Boundary& kept = boundaries_[type + slot];
    if (kept.maturity != put.maturity || kept.rate != put.rate || kept.yield != put.yield ||
        kept.volatility != volatility) {
        kept.maturity = put.maturity;
        kept.rate = put.rate;
        kept.yield = put.yield;
        kept.volatility = volatility;
        solve(kept);
        ++solved_boundaries_;
    }
    return kept;
}

void AloPricer::price(const std::span<const Contract> contracts, double* const prices) {
    forget_boundaries();
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const Contract& contract = contracts[index];
        const UnitPut put = unit_put(contract);
        double price = 0.0;
        if (!may_exercise_early(put)) {
            price = european(put).price;
        } else {
            const Boundary& now = boundary(0, contract, put.volatility);
            price = 1.0 - put.spot;
            if (logarithm(put.spot) > now.log_boundary) {
                price = std::max(held(now, put.spot).price, price);
            }
        }
        prices[index] = unit_value(contract) * price;
    }
}

void AloPricer::greeks(const std::span<const Contract> contracts, Greeks* const results) {
    forget_boundaries();
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const Contract& contract = contracts[index];
        const UnitPut put = unit_put(contract);
        if (!may_exercise_early(put)) {
            results[index] = from_unit_put(contract, european(put));
            continue;
        }
        const double exercised = 1.0 - put.spot;
        const Boundary& now = boundary(0, contract, put.volatility);
        if (logarithm(put.spot) <= now.log_boundary) {
            results[index] = from_unit_put(contract, {exercised, -1.0, 0.0});
            continue;
        }
        // Near the boundary, the option may be exercised at one of the changed volatilities. Its
        // price then jumps slightly, and the small step would magnify that. The value of holding
        // does not jump, so the vega uses it on both sides.
        const auto [price, delta] = held(now, put.spot);
        const double step = volatility_step * put.volatility;
        const double up = held(boundary(1, contract, put.volatility + step), put.spot).price;
        const double down = held(boundary(2, contract, put.volatility - step), put.spot).price;
        results[index] = from_unit_put(
            contract, {std::max(price, exercised), delta, (up - down) / (2.0 * step)});
    }
}

}  // namespace dp::fast
