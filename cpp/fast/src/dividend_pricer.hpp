#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>

#include "dividend_model.hpp"
#include "dividend_network.hpp"
#include "dividend_single.hpp"

// Puts on stocks with cash dividends, from a trained network (task 10C).
namespace dp::fast {

// The largest differences from Python on a test vector, as as_judged() measures them. Those for the
// price, delta, and vega are the ones of task 10B. The others are a tenth of the limits for the
// errors of a network.
inline constexpr std::array<double, 6> dividend_model_tolerance{5e-7, 1e-5, 3e-5, 1e-4, 1e-7, 1e-6};

// Throws std::runtime_error if a test vector gives another result here than in Python.
template <class Pricer>
void compare_with_python(const DividendModel& model, const Pricer& pricer) {
    for (const auto& [problem, spot, expected] : model.tests) {
        const ExpiryTerms terms{problem.rate, problem.yield, problem.maturity, problem.dividends};
        const auto here =
            as_judged(pricer.template quote<true>(terms, spot, 1.0, problem.volatility), spot);
        const auto there = as_judged(expected, spot);
        for (std::size_t k = 0; k < here.size(); ++k) {
            if (!(std::abs(here[k] - there[k]) <= dividend_model_tolerance[k])) {
                throw std::runtime_error("the model gives other results here than in Python");
            }
        }
    }
}

class DividendPricer {
   public:
    // Throws std::runtime_error if this code cannot use the network, or if a test vector gives
    // another result here than in Python.
    explicit DividendPricer(const DividendModel& model) {
        try {
            weights_ = weights_of(model);
            compare_with_python(model, *this);
        } catch (const std::invalid_argument& error) {
            throw std::runtime_error(std::string("cannot use the model: ") + error.what());
        }
    }

    // `quote()` of the result is the price, with the Greeks if there are any. The dividends of
    // `terms` have to stay in memory as long as the result.
    template <bool greeks>
    [[nodiscard]] SinglePut<greeks> put(const ExpiryTerms& terms, const double spot,
                                        const double strike, const double volatility) const {
        SinglePut<greeks> result(terms, spot, strike, volatility);
        result.start();
        std::visit([&](const auto& weights) { result.finish(corrections(*weights, result)); },
                   weights_);
        return result;
    }
    template <bool greeks>
    [[nodiscard]] Quote<greeks> quote(const ExpiryTerms& terms, const double spot,
                                      const double strike, const double volatility) const {
        return put<greeks>(terms, spot, strike, volatility).quote();
    }

   private:
    template <std::size_t Width>
    using Weights = std::unique_ptr<const DividendWeights<Width>>;
    using AnyWeights = std::variant<Weights<32>, Weights<48>, Weights<96>>;

    [[nodiscard]] static AnyWeights weights_of(const DividendModel& model) {
        if (model.form != "corrects_start_curve" || model.widths.size() != 1U) {
            throw std::invalid_argument("it has another form");
        }
        const auto of_width = [&]<std::size_t Width>() -> AnyWeights {
            return std::make_unique<const DividendWeights<Width>>(model.weights);
        };
        switch (model.widths[0]) {
            case 32:
                return of_width.template operator()<32>();
            case 48:
                return of_width.template operator()<48>();
            case 96:
                return of_width.template operator()<96>();
            default:
                throw std::invalid_argument("this program has no network with " +
                                            std::to_string(model.widths[0]) + " units");
        }
    }

    AnyWeights weights_;
};

}  // namespace dp::fast
