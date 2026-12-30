// The network of the pricer for cash dividends against a plain one in double precision.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "dividend_problems.hpp"
#include "dividend_weights.hpp"

namespace {

using dp::fast::correction_terms;
using dp::fast::DividendWeights;
using dp::fast::last_points;
using dp::fast::late_correction_terms;
using dp::fast::NetworkInputs;
using dp::fast::SinglePut;
using dp::fast::wide;
using dp::fast::Wide;

using Numbers = std::vector<double>;

// One layer: a row of weights for each output, and then a constant for each output.
class Layer {
   public:
    Layer(std::span<const double>& file, const std::size_t inputs, const std::size_t outputs,
          const bool constants)
        : inputs_(inputs),
          weights_(file.begin(), file.begin() + static_cast<int>(inputs * outputs)) {
        file = file.subspan(inputs * outputs);
        constants_.resize(outputs);
        if (constants) {
            constants_.assign(file.begin(), file.begin() + static_cast<int>(outputs));
            file = file.subspan(outputs);
        }
    }
    [[nodiscard]] Numbers operator()(const std::span<const double> x) const {
        Numbers result = constants_;
        for (std::size_t output = 0; output < result.size(); ++output) {
            for (std::size_t input = 0; input < inputs_; ++input) {
                result[output] += weights_[output * inputs_ + input] * x[input];
            }
        }
        return result;
    }

   private:
    std::size_t inputs_;
    Numbers weights_;
    Numbers constants_;
};

[[nodiscard]] Numbers active(Numbers x) {
    for (double& number : x) {
        number = std::sqrt(1.0 + number * number);
    }
    return x;
}

struct PlainNetwork {
    PlainNetwork(std::span<const double> file, const std::size_t width)
        : late_hidden(file, NetworkInputs::whole, width, true),
          late_terms(file, width, late_correction_terms, true),
          hidden(file, NetworkInputs::whole + NetworkInputs::period, width, true),
          direct(file, NetworkInputs::period, correction_terms, true),
          out(file, width, correction_terms, false) {
        expect_true(file.empty(), "all weights are used");
    }

    // The ten terms for the time before expiry, from the numbers of the option.
    [[nodiscard]] Numbers before_expiry(const Numbers& option) const {
        return late_terms(active(late_hidden(option)));
    }
    // The five terms of a period, from the numbers of the option and then those of the period.
    [[nodiscard]] Numbers of_period(const Numbers& inputs) const {
        Numbers terms = direct(std::span(inputs).subspan(NetworkInputs::whole));
        const Numbers more = out(active(hidden(inputs)));
        for (std::size_t k = 0; k < terms.size(); ++k) {
            terms[k] += more[k];
        }
        return terms;
    }

    Layer late_hidden;
    Layer late_terms;
    Layer hidden;
    Layer direct;
    Layer out;
};

// How much the terms change the gap at a point: Chebyshev polynomials of 2 x - 1. `x` is the square
// root of the time that is left as a share of the time after the last ex-date, and `root` the
// square root of all that time.
[[nodiscard]] double gap(const Numbers& terms, const double x, const double root) {
    const double y = 2.0 * x - 1.0;
    double before = y;  // the polynomials of degree -1 and 0
    double now = 1.0;
    double sum = 0.0;
    for (const double term : terms) {
        sum += term * now;
        const double next = 2.0 * y * now - before;
        before = now;
        now = next;
    }
    return root * x * sum;
}

// Numbers that the pricer passes to its network, in one place of a vector, with their derivatives.
struct Inputs {
    Numbers value;
    std::array<Numbers, 3> by;  // the rate, the volatility, and the date in years

    template <class Vectors>
    void add(const Vectors& vectors, const std::size_t count, const std::size_t place,
             const bool zero) {
        for (std::size_t k = 0; k < count; ++k) {
            value.push_back(zero ? 0.0 : static_cast<double>(vectors[k].value[place]));
            for (std::size_t input = 0; input < 2; ++input) {
                by[input].push_back(zero ? 0.0
                                         : static_cast<double>(vectors[k].others[input][place]));
            }
        }
    }
};

// The change of `f` along the derivatives of its inputs.
template <class Function>
[[nodiscard]] Numbers derivative(const Inputs& inputs, const std::size_t input, const Function& f) {
    double size = 1e-30;
    for (const double x : inputs.by[input]) {
        size = std::max(size, std::abs(x));
    }
    const double step = 1e-5 / size;
    Numbers up = inputs.value;
    Numbers down = inputs.value;
    for (std::size_t k = 0; k < up.size(); ++k) {
        up[k] += step * inputs.by[input][k];
        down[k] -= step * inputs.by[input][k];
    }
    Numbers result = f(up);
    const Numbers below = f(down);
    for (std::size_t k = 0; k < result.size(); ++k) {
        result[k] = (result[k] - below[k]) / (2.0 * step);
    }
    return result;
}

// What an array of 16 numbers holds in one place, in double precision.
template <class Vector>
[[nodiscard]] double at(const Vector& x, const std::size_t place) {
    return static_cast<double>(x[place]);
}

template <std::size_t Width>
void compare(const DividendRequest& request, const std::uint64_t row) {
    const std::vector<double> file = random_weights<Width>(0.3, row);
    expect_true(file.size() == DividendWeights<Width>::count, "number of weights");
    const DividendWeights<Width> weights(file);
    const PlainNetwork plain(file, Width);
    const DividendSample sample = sample_row(request, row);
    const dp::fast::DividendProblem& problem = sample.problem;
    SinglePut<true> put(terms_of(problem), sample.spots[0], 1.0, problem.volatility);
    put.start();
    const auto found = corrections(weights, put);
    const std::string name = "width " + std::to_string(Width) + ", row " + std::to_string(row);

    // The time before expiry. From day to day, it only changes without dividends.
    const double root = std::sqrt(static_cast<double>(put.dates().life));
    Inputs option;
    option.add(numbers_of_option(put.option(), static_cast<float>(root)), NetworkInputs::whole, 0U,
               false);
    for (const double x : option.value) {
        option.by[2].push_back(problem.dividends.empty() ? -0.5 * x / (root * root) : 0.0);
    }
    const auto late = [&](const Numbers& x) { return plain.before_expiry(x); };
    const Numbers terms = late(option.value);
    for (std::size_t point = 0; point < wide; ++point) {
        const double x = at(last_points.root, point);
        const auto added = [&](const auto& all_gaps, const auto& start) {
            return at(all_gaps, point) - at(start, point);
        };
        expect_near(added(found.gaps.value, put.start_gaps().value), gap(terms, x, root), 2e-6,
                    name + ", gap");
        for (std::size_t input = 0; input < 2; ++input) {
            const double expected = gap(derivative(option, input, late), x, root);
            expect_near(added(found.gaps.others[input], put.start_gaps().others[input]), expected,
                        2e-5 * (1.0 + std::abs(expected)), name + ", derivative of a gap");
        }
        if (problem.dividends.empty()) {
            // A day later, the boundary is where it was, but the point is closer to expiry.
            const auto later = [&](const double days) {
                return gap(terms, x * std::sqrt(1.0 - days / (root * root)), root);
            };
            const double step = 1e-5 * root * root;
            const double expected = (later(step) - later(-step)) / (2.0 * step);
            expect_near(added(found.gaps_by_date, put.start_gaps_by_date()), expected,
                        2e-5 * (1.0 + std::abs(expected)), name + ", gap from day to day");
            // That is so if the correction at a time before expiry stays the same. It does not,
            // because the numbers of the option change, and because the correction belongs to the
            // share of the time and not to the time.
            const double all = gap(derivative(option, 2U, late), x, root) -
                               0.5 * gap(terms, x, root) / (root * root);
            expect_near(at(found.moved_gaps, point), all - expected,
                        2e-5 * (1.0 + std::abs(all) + std::abs(expected)), name + ", moved gap");
        }
    }

    // The periods before an ex-date, from the first one in which exercise pays.
    const std::size_t count = put.dates().count;
    if (put.first() == count) {
        return;
    }
    const auto period = [&](const Numbers& x) { return plain.of_period(x); };
    const auto numbers =
        numbers_of_period(put.option(), put.curves(), Wide(put.dates().maturity - put.dates().to),
                          put.later_slopes());
    for (std::size_t i = put.first(); i < count; ++i) {
        Inputs inputs = option;
        inputs.add(numbers, NetworkInputs::own, i, false);
        inputs.add(numbers, NetworkInputs::next, i + 1U, i + 1U >= count);
        inputs.add(numbers, NetworkInputs::after_next, i + 2U, i + 2U >= count);
        const auto check = [&](const Wide& actual, const Numbers& expected, const double tolerance,
                               const std::string& what) {
            double sum = 0.0;
            for (std::size_t k = 0; k < correction_terms; ++k) {
                expect_near(at(actual, k), expected[k], tolerance, name + what);
                sum += expected[k];
            }
            expect_near(at(actual, correction_terms), sum, 2.0 * tolerance, name + what + ", sum");
        };
        check(found.terms[i].value, period(inputs.value), 5e-6, ", term");
        for (std::size_t input = 0; input < 2; ++input) {
            double size = 1.0;
            for (const double x : inputs.by[input]) {
                size = std::max(size, std::abs(x));
            }
            check(found.terms[i].others[input], derivative(inputs, input, period), 5e-6 * size,
                  ", derivative of a term");
        }
        if (i == 0U) {
            const auto by_date = first_numbers_by_date(put);
            double size = 1.0;
            inputs.by[2].assign(inputs.value.size(), 0.0);
            for (std::size_t k = 0; k < by_date.size(); ++k) {
                inputs.by[2][NetworkInputs::whole + k] = static_cast<double>(by_date[k]);
                size = std::max(size, std::abs(static_cast<double>(by_date[k])));
            }
            check(found.first_terms_by_date, derivative(inputs, 2U, period), 5e-6 * size,
                  ", term from day to day");
        }
    }
}

void the_network_matches_a_plain_one() {
    const DividendRequest request = random_problems(4);
    for (std::uint64_t row = 0; row < 300; ++row) {
        compare<32>(request, row);
        compare<48>(request, row);
        compare<96>(request, row);
    }
}

void other_weights_are_refused() {
    std::vector<double> weights = random_weights<32>(0.02, 1);
    const auto refused = [&](const std::string& name) {
        expect_throws<std::invalid_argument>(
            [&] { static_cast<void>(DividendWeights<32>(weights)); }, name);
    };
    expect_throws<std::invalid_argument>([&] { static_cast<void>(DividendWeights<48>(weights)); },
                                         "weights of another network");
    for (const double bad : {std::nan(""), HUGE_VAL, 1e300}) {
        const double good = weights[700];
        weights[700] = bad;
        refused("a weight of " + std::to_string(bad));
        weights[700] = good;
    }
    weights.push_back(0.0);
    refused("one weight too many");
    weights.pop_back();
    static_cast<void>(DividendWeights<32>(weights));
    weights.pop_back();
    refused("one weight is missing");
}

}  // namespace

int main() {
    return run_tests({
        {"the_network_matches_a_plain_one", the_network_matches_a_plain_one},
        {"other_weights_are_refused", other_weights_are_refused},
    });
}
