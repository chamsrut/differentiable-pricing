#pragma once

#include <array>
#include <cstddef>
#include <span>

#include "dp/fast/contract.hpp"
#include "dp/fast/simd.hpp"

// An interpolation table of American prices.
//
// A price divided by its strike depends on four inputs. With v = volatility * sqrt(T), the table
// uses ln(S/K) / v, r T / v, (r - q) T / v, and v. In these units the early-exercise premium
// divided by v changes slowly even for the shortest maturities. The table stores that premium,
// interpolates with a cubic in each direction, and adds the European price in closed form.
namespace dp::fast {

struct Axis {
    double low;
    double high;
    int points;
};

class PriceTable {
   public:
    // Axes in the order above, for the put. Calls use the same table by symmetry, with r and q
    // swapped. Inputs outside the axes are extrapolated and unreliable, and so are yields far below
    // zero, where the prices behind the table are themselves less accurate.
    explicit PriceTable(const std::array<Axis, 4>& axes);

    void price(std::span<const Contract> contracts, double* prices) const;
    [[nodiscard]] std::size_t bytes() const { return premiums_.size() * sizeof(double); }

   private:
    [[nodiscard]] double premium(const std::array<double, 4>& point) const;

    std::array<Axis, 4> axes_;
    AlignedDoubles premiums_;
};

}  // namespace dp::fast
