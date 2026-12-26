#pragma once

#include <array>
#include <span>

#include "dp/fast/contract.hpp"
#include "dp/fast/simd.hpp"

// American prices from the exercise boundary: Andersen, Lake, and Offengenden, "High performance
// American option pricing" (2016), called ALO in this project.
//
// The boundary solves an integral equation. It is stored as a polynomial in the square root of
// time, started from the QD+ approximation, and improved by fixed-point iterations. The price is
// the European price plus an integral over the boundary.
//
// One detail differs from the paper. The integrals use s = tau * sin(theta)^2 for the time since
// the boundary was crossed. The integrand is then smooth at both ends, and a few Gauss-Legendre
// points are enough.
namespace dp::fast {

struct AloSettings {
    int nodes;            // points at which the boundary is solved
    int iterations;       // fixed-point iterations after the start
    int boundary_points;  // quadrature points in each boundary equation
    int price_points;     // quadrature points in the price
};

// Accurate to about 1e-10 of spot, and to 1e-8 in the hardest cases tried. Every other method is
// measured against it. Close to the boundary, delta and vega need this many price points.
inline constexpr AloSettings alo_reference{24, 24, 32, 256};

// Keeps its tables and working memory, so use one object per thread. Within one call, a contract
// reuses the boundary of the last contract of its type if only the spot and the strike differ, so a
// chain of strikes solves the boundary once.
class AloPricer {
   public:
    explicit AloPricer(const AloSettings& settings);

    void price(std::span<const Contract> contracts, double* prices);
    void greeks(std::span<const Contract> contracts, Greeks* results);
    [[nodiscard]] int solved_boundaries() const { return solved_boundaries_; }  // in all calls

   private:
    // Quadrature points for a set of end times, each given as a fraction of the maturity.
    struct Quadrature {
        Quadrature(int points, const AlignedDoubles& root_ends, int ends, int nodes);
        std::size_t stride;         // points per end time, rounded up to whole vectors
        AlignedDoubles root;        // sqrt(s / maturity)
        AlignedDoubles per_root;    // its inverse
        AlignedDoubles weight;      // ds / maturity
        AlignedDoubles polynomial;  // value at the point of each node's basis polynomial
    };

    struct Boundary {
        double maturity{};  // zero until it is solved
        double rate{};
        double yield{};
        double volatility{};
        double log_boundary{};  // now
        // One entry per price point. An exercise at this point happens with probability
        // Phi(-(slope * ln(spot) + offset)), or Phi(-(... + shift)) weighted by the spot.
        AlignedDoubles slope;
        AlignedDoubles offset;
        AlignedDoubles shift;
        AlignedDoubles interest;   // on the strike
        AlignedDoubles dividends;  // on the stock
    };

    struct PriceAndDelta {
        double price;
        double delta;
    };

    void forget_boundaries();
    [[nodiscard]] const Boundary& boundary(std::size_t slot, const Contract& contract,
                                           double volatility);
    void solve(Boundary& boundary);
    [[nodiscard]] Vd gap(const Quadrature& quadrature, std::size_t point) const;
    // The value of holding the unit put, and its slope. Both are smooth in every input, even a
    // little inside the region where the option should be exercised.
    [[nodiscard]] PriceAndDelta held(const Boundary& boundary, double spot) const;

    AloSettings settings_;
    std::size_t node_stride_;
    AlignedDoubles node_root_;  // sqrt(tau / maturity)
    Quadrature equations_;
    Quadrature pricing_;
    std::array<Boundary, 6> boundaries_;  // put and call, at the volatility and bumped both ways
    int solved_boundaries_{0};

    AlignedDoubles gaps_;     // ln(boundary at expiry / boundary) at each node
    AlignedDoubles squares_;  // their squares, which the polynomial interpolates
    AlignedDoubles interest_;
    AlignedDoubles dividends_;
    AlignedDoubles node_interest_;
    AlignedDoubles node_dividends_;
};

}  // namespace dp::fast
