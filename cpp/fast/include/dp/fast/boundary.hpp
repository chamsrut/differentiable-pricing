#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>

#include "dp/fast/alo.hpp"
#include "dp/fast/contract.hpp"

// American prices from an exercise boundary that something else supplies (task 10B).
//
// The price of a put is the European price plus an integral over the boundary, as in alo.hpp. ALO's
// iterations, a table, or a small network give the boundary. All of them share the code here, so
// that their prices and times can be compared.
namespace dp::fast {

// The put with a maturity of one that has the same price, without its spot. Its boundary depends on
// nothing else.
struct Scaled {
    double rate;           // rate * maturity
    double yield;          // yield * maturity
    double deviation;      // volatility * sqrt(maturity)
    double per_deviation;  // its inverse
    double drift;          // (rate - yield) / deviation - deviation / 2
};

[[nodiscard]] inline Scaled scaled(const double rate, const double yield, const double deviation) {
    const double per_deviation = 1.0 / deviation;
    return {rate, yield, deviation, per_deviation,
            (rate - yield) * per_deviation - 0.5 * deviation};
}

// Finds the boundary of a put that may be exercised early.
class BoundarySource {
   public:
    BoundarySource() = default;
    BoundarySource(const BoundarySource&) = delete;
    BoundarySource& operator=(const BoundarySource&) = delete;
    virtual ~BoundarySource() = default;

    // How many points the price integral has: 7, 15, 23, or 31.
    [[nodiscard]] virtual int points() const = 0;
    // Writes ln(strike / boundary), in standard deviations, at every point of the price integral
    // and, last, now. That is one number more than there are points.
    virtual void find(const Scaled& put, double* gaps) const = 0;
};

// What iterations, a table, or a network improve.
enum class Start {
    first_guess,   // QD+
    shared_curve,  // a curve that nearly all puts share, see shared_curve.hpp
    expiry,        // a simple curve that is right only at expiry
};

// ALO's iterations, written to be as fast as they get on one core. Works with 4 to 8, 10, 12, or 16
// nodes, with 4, 8, or 16 boundary points, and with 7, 15, 23, or 31 price points. The shared curve
// exists only in single precision.
[[nodiscard]] std::shared_ptr<const BoundarySource> alo_boundary(const AloSettings& settings,
                                                                 bool single_precision,
                                                                 Start start = Start::first_guess);

// The boundary behind the training labels, looked up in a table and interpolated with cubics in
// three numbers that describe a put. Like the network, the table holds only the difference from its
// start. It has one grid for positive and one for negative yields, each with this many points per
// axis. Works with 15 price points. Filling the largest one that task 10B uses takes some seconds.
[[nodiscard]] std::shared_ptr<const BoundarySource> boundary_table(
    const std::array<int, 3>& points, Start start = Start::first_guess);
[[nodiscard]] std::size_t boundary_table_bytes(const std::array<int, 3>& points);

// Close to the boundary, the pricer subtracts its own error at the boundary, less and less up to
// this many standard deviations away.
inline constexpr double known_error_reach = 0.25;

// Prices contracts with the boundaries of `source`. Within one call, a contract uses the boundary
// of the last contract of its type again if only the spot and the strike differ, so a chain of
// strikes needs it once. Use one object per thread.
class BoundaryPricer {
   public:
    explicit BoundaryPricer(std::shared_ptr<const BoundarySource> source,
                            double reach = known_error_reach);
    BoundaryPricer(BoundaryPricer&&) noexcept;
    BoundaryPricer& operator=(BoundaryPricer&&) noexcept;
    ~BoundaryPricer();

    void price(std::span<const Contract> contracts, double* prices);
    void greeks(std::span<const Contract> contracts, Greeks* results);

    class Engine;  // one for every number of price points

   private:
    std::unique_ptr<Engine> engine_;
};

}  // namespace dp::fast
