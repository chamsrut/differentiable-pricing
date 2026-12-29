#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "dividend_model.hpp"
#include "dividend_pricer.hpp"
#include "dividend_single.hpp"
#include "jet.hpp"

// The control of task 10C: a plain network that returns the value of early exercise. It shows
// whether the formula of the pricer is necessary. So it is written to be simple, not fast.
//
// Its first part reads the dividends one by one, from the last one back to the first, and remembers
// some numbers. Two more layers see these numbers, the option, and the spot. Their result, times
// the interest on the strike until expiry, is what early exercise adds to the European price. It
// cannot be worth more than that interest.
//
// The weights are those of the memory, of the two layers, and of the result. Each has one row of
// weights for each output, and then one constant for each output.
namespace dp::fast {

class PlainDividendPricer {
   public:
    // Throws std::runtime_error if this code cannot use the network, or if a test vector gives
    // another result here than in Python.
    explicit PlainDividendPricer(const DividendModel& model) : weights_(model.weights) {
        if (model.form != "value_of_early_exercise" || model.widths.size() != 2U) {
            throw std::runtime_error("cannot use the model: it has another form");
        }
        remembered_ = model.widths[0];
        units_ = model.widths[1];
        const std::size_t needed = remembered_ * (of_option + of_dividend + remembered_ + 1U) +
                                   units_ * (remembered_ + of_option + 2U) +
                                   units_ * (units_ + 1U) + units_ + 1U;
        if (weights_.size() != needed) {
            throw std::runtime_error("cannot use the model: it needs " + std::to_string(needed) +
                                     " weights");
        }
        compare_with_python(model, *this);
    }

    template <bool greeks>
    [[nodiscard]] Quote<greeks> quote(const ExpiryTerms& terms, const double spot,
                                      const double strike, const double volatility) const {
        const SinglePut<greeks> put(terms, spot, strike, volatility);
        const OptionValue<greeks> european = put.european();
        const double exercise = strike - spot;
        const auto early = early_exercise<greeks>(terms, spot / strike, strike, volatility);
        if constexpr (greeks) {
            AllGreeks result = quote_of(terms, spot, volatility, european);
            result.price += strike * early.value;
            if (result.price <= exercise) {
                return exercised_put<true>(spot, strike);
            }
            result.delta += strike * early.spot[0] / spot;
            result.gamma += strike * (early.spot[1] - early.spot[0]) / (spot * spot);
            result.rho += strike * early.others[0];
            result.vega += strike * early.others[1];
            result.theta += strike * early.others[2];
            return result;
        } else {
            return std::max(quote_of(terms, spot, volatility, european) + strike * early, exercise);
        }
    }

   private:
    static constexpr std::size_t of_option = 3;
    static constexpr std::size_t of_dividend = 4;

    // Derivatives in ln(spot), and in the rate, the volatility, and the date.
    template <bool greeks>
    using Real = std::conditional_t<greeks, Jet<double, 2, 3>, double>;

    template <class T>
    [[nodiscard]] static T number(const double value, const std::size_t input, const double slope) {
        if constexpr (jet::TraitsOf<T>::jet) {
            T result;
            result.value = value;
            result.others[input] = slope;
            return result;
        } else {
            return value;
        }
    }
    template <class T>
    [[nodiscard]] static T inverse(const T& x) {
        const double f = 1.0 / jet::value(x);
        return jet::chain(x, f, -f * f, 2.0 * f * f * f);
    }
    template <class T>
    [[nodiscard]] static T root(const T& x) {
        const double f = std::sqrt(jet::value(x));
        return jet::chain(x, f, 0.5 / f, -0.25 / (f * f * f));
    }
    template <class T>
    [[nodiscard]] static T log_of(const T& x) {
        const double f = 1.0 / jet::value(x);
        return jet::chain(x, std::log(jet::value(x)), f, -f * f);
    }
    // x / sqrt(1 + x^2)
    template <class T>
    [[nodiscard]] static T active(const T& x) {
        const double value = jet::value(x);
        const double per_root = 1.0 / std::sqrt(1.0 + value * value);
        const double cube = per_root * per_root * per_root;
        return jet::chain(x, value * per_root, cube, -3.0 * value * cube * per_root * per_root);
    }

    // The results of one layer, whose weights begin at `place`. Moves `place` to the next layer.
    template <class T>
    [[nodiscard]] std::vector<T> layer(const std::vector<T>& inputs, const std::size_t outputs,
                                       std::size_t& place) const {
        const std::span<const double> matrix(&weights_[place], outputs * inputs.size());
        const std::span<const double> constants(&weights_[place + matrix.size()], outputs);
        place += matrix.size() + outputs;
        std::vector<T> results(outputs);
        for (std::size_t row = 0; row < outputs; ++row) {
            T sum{};
            for (std::size_t k = 0; k < inputs.size(); ++k) {
                sum = sum + inputs[k] * matrix[row * inputs.size() + k];
            }
            results[row] = sum + constants[row];
        }
        return results;
    }

    // What early exercise is worth, in units of the strike. So is the spot.
    template <bool greeks>
    [[nodiscard]] Real<greeks> early_exercise(const ExpiryTerms& terms, const double spot,
                                              const double strike, const double volatility_) const {
        using T = Real<greeks>;
        const T rate = number<T>(terms.rate, 0U, 1.0);
        const T volatility = number<T>(volatility_, 1U, 1.0);
        // The date moves on, and everything comes closer.
        const auto until = [](const double time) { return number<T>(time, 2U, -1.0); };
        const T maturity = until(terms.maturity);
        const T per_maturity = inverse(maturity);
        const T root_of_life = root(maturity);
        const T deviation = volatility * root_of_life;
        const T per_deviation = inverse(deviation);
        const T interest = rate * maturity * per_deviation;
        const T difference = (interest - terms.borrow * maturity * per_deviation) * 10.0;
        const std::array<T, of_option> option{
            log_of(T(interest + 0.01)),
            log_of(T(difference + root(T(difference * difference + 1.0)))),
            log_of(T(deviation + 0.02))};

        std::vector<T> memory(remembered_);
        std::size_t next_layer = 0;
        for (std::size_t i = terms.dividends.size(); i-- > 0U;) {
            const T date = until(terms.dividends[i].ex_time);
            // The time since the ex-date before does not change, but the time since today does.
            const T since =
                i > 0U ? T{} + (terms.dividends[i].ex_time - terms.dividends[i - 1U].ex_time)
                       : date;
            const double amount = terms.dividends[i].amount / strike;
            std::vector<T> inputs(option.begin(), option.end());
            inputs.push_back(root(T(date * per_maturity)));
            inputs.push_back(root(T(since * per_maturity)));
            inputs.push_back(amount * inverse(T(rate * since + amount)));
            inputs.push_back(log_of(T(amount * per_deviation)));
            inputs.insert(inputs.end(), memory.begin(), memory.end());
            next_layer = 0;
            memory = layer(inputs, remembered_, next_layer);
            for (T& unit : memory) {
                unit = active(unit);
            }
        }
        next_layer = remembered_ * (of_option + of_dividend + remembered_ + 1U);

        std::vector<T> values = memory;
        values.insert(values.end(), option.begin(), option.end());
        T log_spot = T{} + std::log(spot);
        if constexpr (greeks) {
            log_spot.spot[0] = 1.0;
        }
        values.push_back(log_spot * per_deviation);
        for (int hidden = 0; hidden < 2; ++hidden) {
            values = layer(values, units_, next_layer);
            for (T& unit : values) {
                unit = active(unit);
            }
        }
        const T result = layer(values, 1U, next_layer)[0];
        const T earned = rate * maturity;
        const double left = std::exp(-jet::value(earned));
        return result * jet::chain(earned, 1.0 - left, left, -left);
    }

    std::size_t remembered_{};
    std::size_t units_{};
    std::vector<double> weights_;
};

}  // namespace dp::fast
