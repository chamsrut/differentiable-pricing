#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "dp/fast/contract.hpp"
#include "dp/fast/math.hpp"

// Random contracts for the dataset. A contract depends only on the seed, its partition, and its row
// number, so parts can be generated in any order, on any machine, and with any number of cores.

// The random numbers of one row: SplitMix64 (Steele, Lea, and Flood, 2014), started from a hash of
// the three numbers that identify the row.
class RowRandom {
   public:
    RowRandom(const std::uint64_t seed, const std::uint64_t partition, const std::uint64_t row)
        : state_(mix(mix(mix(seed) + partition) + row)) {}

    // Uniform in [low, high).
    [[nodiscard]] double between(const double low, const double high) {
        state_ += 0x9e3779b97f4a7c15ULL;
        return low + (high - low) * (static_cast<double>(mix(state_) >> 11U) * 0x1p-53);
    }

   private:
    [[nodiscard]] static std::uint64_t mix(std::uint64_t bits) {
        bits = (bits ^ (bits >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        bits = (bits ^ (bits >> 27U)) * 0x94d049bb133111ebULL;
        return bits ^ (bits >> 31U);
    }

    std::uint64_t state_;
};

struct Range {
    double low;
    double high;
};

struct Stratum {
    double weight;
    bool puts;
    bool calls;
    Range spot;
    Range log_moneyness;  // ln(spot / strike)
    Range maturity;
    Range rate;
    Range dividend_yield;
    Range volatility;
};

struct Sample {
    dp::fast::Contract contract;
    std::size_t stratum;
};

[[nodiscard]] inline Sample sample(const std::span<const Stratum> strata,
                                   const double largest_deviation, RowRandom random) {
    double total = 0.0;
    for (const Stratum& stratum : strata) {
        total += stratum.weight;
    }
    std::size_t index = 0;
    double target = random.between(0.0, total);
    while (index + 1U < strata.size() && target >= strata[index].weight) {
        target -= strata[index].weight;
        ++index;
    }
    const Stratum& stratum = strata[index];

    const auto draw = [&](const Range& range) { return random.between(range.low, range.high); };
    const bool put = random.between(0.0, 1.0) < 0.5 ? stratum.puts : !stratum.calls;
    const double spot = draw(stratum.spot);
    const double maturity = draw(stratum.maturity);
    const double rate = draw(stratum.rate);
    const double yield = draw(stratum.dividend_yield);
    const double volatility = draw(stratum.volatility);
    const double widest = largest_deviation * volatility * std::sqrt(maturity);
    const Range strikes{std::max(stratum.log_moneyness.low, -widest),
                        std::min(stratum.log_moneyness.high, widest)};
    if (strikes.low > strikes.high) {
        throw std::runtime_error("a stratum has strikes only beyond the largest deviation");
    }
    const double log_moneyness = draw(strikes);
    const double strike = spot * dp::fast::exponential(-log_moneyness);
    return {{put ? dp::OptionType::put : dp::OptionType::call,
             {spot, strike, maturity, rate, yield, volatility}},
            index};
}
