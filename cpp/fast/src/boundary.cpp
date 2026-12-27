#include "dp/fast/boundary.hpp"

#include <stdexcept>
#include <utility>

#include "boundary_pricer.hpp"
#include "boundary_solver.hpp"

namespace dp::fast {
namespace {

// Calls `action` with the number as a constant that templates can use.
template <int First, int... Others, class Action>
[[nodiscard]] auto with_constant(const int number, const char* const message,
                                 const Action& action) {
    if (number == First) {
        return action(std::integral_constant<int, First>{});
    }
    if constexpr (sizeof...(Others) > 0U) {
        return with_constant<Others...>(number, message, action);
    } else {
        throw std::invalid_argument(message);
    }
}

template <class V>
[[nodiscard]] std::shared_ptr<const BoundarySource> make_alo_boundary(const AloSettings& settings,
                                                                      const Start start) {
    using Source = std::shared_ptr<const BoundarySource>;
    if (settings.iterations < 0) {
        throw std::invalid_argument("ALO needs a number of iterations");
    }
    const std::span<const double> left = with_constant<7, 15, 23, 31>(
        settings.price_points, "unsupported number of price points", [](const auto points) {
            return std::span<const double>(price_rule<decltype(points)::value>.left);
        });
    return with_constant<4, 5, 6, 7, 8, 10, 12, 16>(
        settings.nodes, "unsupported number of nodes", [&](const auto nodes) {
            return with_constant<4, 8, 16>(
                settings.boundary_points, "unsupported number of boundary points",
                [&](const auto points) -> Source {
                    return std::make_shared<
                        AloBoundary<V, decltype(nodes)::value, decltype(points)::value>>(
                        settings.iterations, left, start);
                });
        });
}

}  // namespace

std::shared_ptr<const BoundarySource> alo_boundary(const AloSettings& settings,
                                                   const bool single_precision, const Start start) {
    return single_precision ? make_alo_boundary<Vs>(settings, start)
                            : make_alo_boundary<Vd>(settings, start);
}

BoundaryPricer::BoundaryPricer(std::shared_ptr<const BoundarySource> source, const double reach) {
    if (source == nullptr || !(reach >= 0.0)) {
        throw std::invalid_argument("a boundary pricer needs a source and a reach");
    }
    engine_ = with_constant<7, 15, 23, 31>(
        source->points(), "unsupported number of price points",
        [&](const auto points) -> std::unique_ptr<Engine> {
            return std::make_unique<FormulaEngine<decltype(points)::value>>(std::move(source),
                                                                            reach);
        });
}

BoundaryPricer::BoundaryPricer(BoundaryPricer&&) noexcept = default;
BoundaryPricer& BoundaryPricer::operator=(BoundaryPricer&&) noexcept = default;
BoundaryPricer::~BoundaryPricer() = default;

void BoundaryPricer::price(const std::span<const Contract> contracts, double* prices) {
    engine_->forget();
    for (const Contract& contract : contracts) {
        *prices++ = engine_->price(contract, unit_put(contract));
    }
}

void BoundaryPricer::greeks(const std::span<const Contract> contracts, Greeks* results) {
    engine_->forget();
    for (const Contract& contract : contracts) {
        *results++ = engine_->greeks(contract, unit_put(contract));
    }
}

}  // namespace dp::fast
