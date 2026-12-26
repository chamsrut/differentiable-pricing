// The random contracts of the dataset generator.

#include <array>
#include <vector>

#include "../apps/sampling.hpp"
#include "check.hpp"

namespace {

constexpr double largest_deviation = 2.0;

const std::vector<Stratum> strata = {
    {.weight = 0.5,
     .puts = true,
     .calls = true,
     .spot = {50.0, 150.0},
     .log_moneyness = {-0.3, 0.4},
     .maturity = {0.25, 2.0},
     .rate = {-0.02, 0.0},
     .dividend_yield = {0.0, 0.05},
     .volatility = {0.1, 0.5}},
    {.weight = 0.3,
     .puts = false,
     .calls = true,
     .spot = {10.0, 20.0},
     .log_moneyness = {0.0, 0.1},
     .maturity = {0.01, 0.02},
     .rate = {0.0, 0.1},
     .dividend_yield = {0.1, 0.2},
     .volatility = {0.5, 1.0}},
    {.weight = 0.2,
     .puts = true,
     .calls = false,
     .spot = {1.0, 2.0},
     .log_moneyness = {-0.5, 0.0},
     .maturity = {0.01, 3.0},
     .rate = {0.05, 0.1},
     .dividend_yield = {0.0, 0.0},
     .volatility = {0.1, 0.3}},
};

// The first numbers of SplitMix64 from state zero, as published with the algorithm.
void test_known_numbers() {
    RowRandom random(0U, 0U, 0U);
    for (const std::uint64_t expected :
         {0xe220a8397b1dcdafULL, 0x6e789e6aa1b965f4ULL, 0x06c45d188009454fULL}) {
        expect_near(random.between(0.0, 1.0), static_cast<double>(expected >> 11U) * 0x1p-53, 0.0,
                    "SplitMix64 gives its published numbers");
    }
}

void test_samples() {
    constexpr int count = 100'000;
    std::array<int, 3> drawn{};
    std::array<int, 3> puts{};
    std::array<double, 6> position{};  // average place inside the range
    const auto inside = [&](const std::size_t variable, const double value, const Range& range) {
        expect_true(value >= range.low && value <= range.high, "a value is outside its range");
        if (range.high > range.low) {
            position[variable] += (value - range.low) / (range.high - range.low) / count;
        } else {
            position[variable] += 0.5 / count;
        }
    };
    for (std::uint64_t row = 0; row < count; ++row) {
        const auto [contract, index] = sample(strata, largest_deviation, RowRandom(7U, 1U, row));
        const auto& [type, input] = contract;
        const Stratum& stratum = strata[index];
        ++drawn[index];
        puts[index] += type == dp::OptionType::put ? 1 : 0;
        const double widest = largest_deviation * input.volatility * std::sqrt(input.maturity);
        const double log_moneyness = std::log(input.spot / input.strike);
        inside(0U, input.spot, stratum.spot);
        inside(1U, input.maturity, stratum.maturity);
        inside(2U, input.rate, stratum.rate);
        inside(3U, input.dividend_yield, stratum.dividend_yield);
        inside(4U, input.volatility, stratum.volatility);
        expect_true(log_moneyness > std::max(stratum.log_moneyness.low, -widest) - 1e-14 &&
                        log_moneyness < std::min(stratum.log_moneyness.high, widest) + 1e-14,
                    "the strike is outside its range");
    }
    // Five standard deviations of each average.
    for (std::size_t index = 0; index < strata.size(); ++index) {
        expect_near(static_cast<double>(drawn[index]) / count, strata[index].weight, 0.008,
                    "strata are drawn by weight");
    }
    expect_near(static_cast<double>(puts[0]) / drawn[0], 0.5, 0.012, "half are puts");
    expect_true(puts[1] == 0 && puts[2] == drawn[2], "a stratum of one type has only that type");
    for (std::size_t variable = 0; variable < 5U; ++variable) {
        expect_near(position[variable], 0.5, 0.005, "values are uniform in their ranges");
    }
}

void test_impossible_strikes() {
    std::vector<Stratum> far = strata;
    far[2].log_moneyness = {-0.5, -0.4};
    expect_throws<std::runtime_error>(
        [&] {
            for (std::uint64_t row = 0; row < 100U; ++row) {
                static_cast<void>(sample(far, 0.1, RowRandom(7U, 1U, row)));
            }
        },
        "strikes beyond the largest deviation are refused");
}

void test_rows_differ() {
    const auto spot = [](const std::uint64_t seed, const std::uint64_t partition,
                         const std::uint64_t row) {
        return sample(strata, largest_deviation, RowRandom(seed, partition, row))
            .contract.input.spot;
    };
    expect_near(spot(1U, 2U, 3U), spot(1U, 2U, 3U), 0.0, "a row can be drawn again");
    for (const double other : {spot(2U, 2U, 3U), spot(1U, 3U, 3U), spot(1U, 2U, 4U),
                               spot(1U, 3U, 2U), spot(2U, 1U, 3U)}) {
        expect_true(spot(1U, 2U, 3U) != other, "seed, partition, and row all matter");
    }
}

}  // namespace

int main() {
    return run_tests({{"known numbers", test_known_numbers},
                      {"samples", test_samples},
                      {"impossible strikes", test_impossible_strikes},
                      {"rows differ", test_rows_differ}});
}
