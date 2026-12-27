#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#include "boundary_inputs.hpp"
#include "boundary_pricer.hpp"
#include "boundary_solver.hpp"
#include "dp/fast/boundary.hpp"
#include "shared_curve.hpp"

// What a network or a table corrects, at the points of the price integral and now.
namespace dp::fast {

template <int Points>
class BoundaryStart {
   public:
    static constexpr std::size_t moments = PriceRule<Points>::size;
    using Gaps = std::array<float, moments>;

    // Start::expiry limits the gap at expiry to `widest` standard deviations.
    BoundaryStart(const Start start, const double sharpness, const double widest)
        : start_(start), sharpness_(sharpness), widest_(widest) {
        for (std::size_t moment = 0; moment < moments; ++moment) {
            const double root = price_rule<Points>.left[moment];
            left_[moment] = static_cast<float>(root);
            per_left_[moment] = static_cast<float>(1.0 / root);
            log_left_[moment] = static_cast<float>(logarithm(root));
        }
    }

    // Writes the gaps and returns the four numbers of boundary_inputs.hpp.
    [[nodiscard]] Vs find(const Scaled& put, Gaps& gaps) const {
        const auto set = [&](const auto& gaps_at) {
            for (std::size_t moment = 0; moment < moments; moment += elements<Vs>) {
                store_vector<Vs>(&gaps[moment], gaps_at(left(moment), moment));
            }
        };
        if (start_ == Start::shared_curve) {
            const SharedCurve curve(put, true, sharpness_);
            set([&](const Vs root, const std::size_t moment) {
                return curve.gaps(root, load_vector<Vs>(&per_left_[moment]),
                                  load_vector<Vs>(&log_left_[moment]));
            });
            return curve.inputs();
        }
        if (start_ == Start::first_guess) {
            constexpr int steps = 2;
            set([&](const Vs root, const std::size_t moment) {
                return FirstGuess<Vs>(put, root, load_vector<Vs>(&per_left_[moment])).gaps(steps);
            });
        } else {
            const float expiry =
                put.yield <= put.rate
                    ? 0.0F
                    : static_cast<float>(
                          std::min(logarithm(put.yield / put.rate) * put.per_deviation, widest_));
            set([&](const Vs root, const std::size_t) {
                return (square_root(root * root + expiry * expiry) + expiry) * 0.5F;
            });
        }
        return boundary_inputs(put, sharpness_);
    }

    // The square roots of the time left, as shares of the life.
    [[nodiscard]] Vs left(const std::size_t moment) const {
        return load_vector<Vs>(&left_[moment]);
    }

   private:
    Start start_;
    double sharpness_;
    double widest_;
    alignas(64) Gaps left_{};
    alignas(64) Gaps per_left_{};
    alignas(64) Gaps log_left_{};
};

}  // namespace dp::fast
