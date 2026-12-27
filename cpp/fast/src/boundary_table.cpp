#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "boundary_inputs.hpp"
#include "boundary_pricer.hpp"
#include "boundary_solver.hpp"
#include "dp/fast/boundary.hpp"

namespace dp::fast {
namespace {

constexpr int price_points = 15;
constexpr std::size_t moments = PriceRule<price_points>::size;
constexpr int first_guess_steps = 2;

// What fills the table: the boundary behind the training labels.
constexpr AloSettings exact{16, 10, 16, price_points};

class BoundaryTable final : public BoundarySource {
   public:
    BoundaryTable(const std::array<int, 3>& points, const bool first_guess)
        : first_guess_(first_guess), sharpness_(first_guess ? 1.0 : points[0] / 4.0) {
        if (*std::min_element(points.begin(), points.end()) < 4) {
            throw std::invalid_argument("a cubic needs four points in every direction");
        }
        for (std::size_t moment = 0; moment < moments; ++moment) {
            left_[moment] = static_cast<float>(price_rule<price_points>.left[moment]);
            per_left_[moment] = static_cast<float>(1.0 / price_rule<price_points>.left[moment]);
        }
        // The axes reach a little further than configs/american_dataset_v2.toml. Beyond them, the
        // outermost value is used.
        const auto [first, carry, deviation] = points;
        const Axis yields(std::asinh(-200.0 * sharpness_) - 0.01,
                          std::asinh(30.0 * sharpness_) + 0.01, first);
        const Axis deviations(std::log(0.0225), std::log(1.42), deviation);
        grids_[0].axes = {yields, Axis(std::log(0.0101), std::log(2.91), carry), deviations};
        grids_[1].axes = {Axis(std::log(0.0101), std::log(2.51), first), Axis(0.0, 1.0, carry),
                          deviations};
        const auto solver = alo_boundary(exact, false);
        for (std::size_t grid = 0; grid < grids_.size(); ++grid) {
            fill(grids_[grid], grid == 1U, *solver);
        }
    }

    [[nodiscard]] int points() const override { return price_points; }

    void find(const Scaled& put, double* const gaps) const override {
        alignas(64) Inputs inputs;
        store_vector<Vs>(inputs.data(), boundary_inputs(put, sharpness_));
        const bool negative = put.yield < 0.0;
        const Grid& grid = grids_[negative ? 1U : 0U];
        const std::array<float, 3> at =
            negative ? std::array{inputs[0], static_cast<float>(put.yield / (put.yield - put.rate)),
                                  inputs[3]}
                     : std::array{inputs[1], inputs[2], inputs[3]};
        std::array<std::size_t, 3> start{};
        std::array<std::array<float, 4>, 3> weights{};
        for (std::size_t axis = 0; axis < 3U; ++axis) {
            const auto& [low, per_step, points] = grid.axes[axis];
            // In this order, anything that is not a number ends up at the start of the axis.
            const float place = std::min(std::max(0.0F, (at[axis] - low) * per_step),
                                         static_cast<float>(points - 1));
            const int first = std::clamp(static_cast<int>(place) - 1, 0, points - 4);
            start[axis] = static_cast<std::size_t>(first);
            // The cubic through four neighbours.
            const float x = place - static_cast<float>(first);
            const float x1 = x - 1.0F;
            const float x2 = x - 2.0F;
            const float x3 = x - 3.0F;
            weights[axis] = {x1 * x2 * x3 * (-1.0F / 6.0F), x * x2 * x3 * 0.5F, x * x1 * x3 * -0.5F,
                             x * x1 * x2 * (1.0F / 6.0F)};
        }
        const auto rows = static_cast<std::size_t>(grid.axes[1].points);
        const auto columns = static_cast<std::size_t>(grid.axes[2].points);
        alignas(64) std::array<float, moments> result;
        const float expiry = gap_at_expiry(put);
        for (std::size_t moment = 0; moment < moments; moment += elements<Vs>) {
            Vs total{};
#pragma GCC unroll 4
            for (std::size_t plane = 0; plane < 4U; ++plane) {
                Vs sum{};
#pragma GCC unroll 4
                for (std::size_t row = 0; row < 4U; ++row) {
                    const float* const entry =
                        &grid.values[(((start[0] + plane) * rows + start[1] + row) * columns +
                                      start[2]) *
                                         moments +
                                     moment];
                    const Vs line = (load_vector<Vs>(entry) * weights[2][0] +
                                     load_vector<Vs>(entry + moments) * weights[2][1]) +
                                    (load_vector<Vs>(entry + 2U * moments) * weights[2][2] +
                                     load_vector<Vs>(entry + 3U * moments) * weights[2][3]);
                    sum += line * weights[1][row];
                }
                total += sum * weights[0][plane];
            }
            store_vector<Vs>(&result[moment],
                             base(put, expiry, moment) + load_vector<Vs>(&left_[moment]) * total);
        }
        std::copy(result.begin(), result.end(), gaps);
    }

   private:
    struct Axis {
        Axis() = default;
        Axis(const double first, const double last, const int count)
            : low(static_cast<float>(first)),
              per_step(static_cast<float>((count - 1) / (last - first))),
              points(count) {}
        [[nodiscard]] double value(const int index) const {
            return static_cast<double>(low) + index / static_cast<double>(per_step);
        }
        float low{};
        float per_step{};
        int points{};
    };

    // For a positive yield, the axes are the last three of the network's inputs. For a negative
    // one, they are its first input, the share of the yield in rate + |yield|, and the last input.
    // Each entry holds the difference from `base` at every moment.
    struct Grid {
        std::array<Axis, 3> axes{};
        std::vector<float, AlignedAllocator<float>> values{};
    };

    // What the entries are added to: the first guess, or a simple curve with the right value at
    // expiry. Attempt 3 of task 10B uses the same curve.
    [[nodiscard]] Vs base(const Scaled& put, const float expiry, const std::size_t moment) const {
        const Vs left = load_vector<Vs>(&left_[moment]);
        return first_guess_ ? FirstGuess<Vs>(put, left, load_vector<Vs>(&per_left_[moment]))
                                  .gaps(first_guess_steps)
                            : (square_root(left * left + expiry * expiry) + expiry) * 0.5F;
    }
    // Only the simple curve needs it. With a low volatility and a short maturity, the gap can be
    // hundreds of standard deviations wide. The limit only keeps it finite.
    [[nodiscard]] float gap_at_expiry(const Scaled& put) const {
        return first_guess_ || put.yield <= put.rate
                   ? 0.0F
                   : static_cast<float>(
                         std::min(logarithm(put.yield / put.rate) * put.per_deviation, 1000.0));
    }

    void fill(Grid& grid, const bool negative, const BoundarySource& solver) {
        const auto& axes = grid.axes;
        for (int plane = 0; plane < axes[0].points; ++plane) {
            for (int row = 0; row < axes[1].points; ++row) {
                for (int column = 0; column < axes[2].points; ++column) {
                    const double first = axes[0].value(plane);
                    const double second = axes[1].value(row);
                    const double deviation = std::exp(axes[2].value(column)) - 0.02;
                    double a = 0.0;
                    double b = 0.0;
                    if (negative) {
                        const double carry = std::exp(first) - 0.01;
                        const double share = std::clamp(second, 0.0, 1.0);
                        a = carry * (1.0 - share);
                        b = -carry * share;
                    } else {
                        // Some entries next to a yield of zero need a negative yield. Without them,
                        // the table would have a kink there.
                        a = std::exp(second) - 0.01;
                        b = std::max(a + std::sinh(first) / sharpness_ * (a + 0.001) * deviation,
                                     -1.2 * a);
                    }
                    const Scaled put = scaled(a * deviation, b * deviation, deviation);
                    alignas(64) std::array<double, moments> gaps;
                    solver.find(put, gaps.data());
                    const float expiry = gap_at_expiry(put);
                    for (std::size_t moment = 0; moment < moments; moment += elements<Vs>) {
                        alignas(64) std::array<float, elements<Vs>> bases;
                        store_vector<Vs>(bases.data(), base(put, expiry, moment));
                        for (std::size_t next = 0; next < bases.size(); ++next) {
                            const double difference =
                                (gaps[moment + next] - static_cast<double>(bases[next])) /
                                price_rule<price_points>.left[moment + next];
                            grid.values.push_back(
                                static_cast<float>(std::clamp(difference, -3.0, 3.0)));
                        }
                    }
                }
            }
        }
    }

    bool first_guess_;
    // Without the first guess, the boundary bends sharply where the yield is close to the rate, so
    // the first axis has more of its points there.
    double sharpness_;
    std::array<Grid, 2> grids_{};
    alignas(64) std::array<float, moments> left_{};
    alignas(64) std::array<float, moments> per_left_{};
};

}  // namespace

std::shared_ptr<const BoundarySource> boundary_table(const std::array<int, 3>& points,
                                                     const bool first_guess) {
    return std::make_shared<BoundaryTable>(points, first_guess);
}

std::size_t boundary_table_bytes(const std::array<int, 3>& points) {
    std::size_t entries = 2;
    for (const int count : points) {
        entries *= static_cast<std::size_t>(count);
    }
    return entries * moments * sizeof(float);
}

}  // namespace dp::fast
