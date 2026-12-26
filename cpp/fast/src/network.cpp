#include "dp/fast/network.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "boundary_inputs.hpp"
#include "boundary_pricer.hpp"
#include "boundary_solver.hpp"
#include "model_file.hpp"
#include "network_layers.hpp"

namespace dp::fast {
namespace {

constexpr int price_points = 15;
constexpr std::size_t moments = PriceRule<price_points>::size;
constexpr int first_guess_steps = 2;

// What prices a contract outside the trained range: the method behind the training labels. Cheaper
// settings are off by up to 1e-3 of spot when the volatility is low and the maturity long.
constexpr AloSettings fallback{16, 10, 16, 96};

using Engine = BoundaryPricer::Engine;

// --- Inputs --------------------------------------------------------------------------------------

// Moves every input from its range in the training data to between -1 and 1.
class InputScale {
   public:
    explicit InputScale(const std::array<Interval, 4>& ranges) {
        for (std::size_t input = 0; input < ranges.size(); ++input) {
            const auto [low, high] = ranges[input];
            middle_[input] = static_cast<float>(0.5 * (low + high));
            per_half_[input] = static_cast<float>(2.0 / (high - low));
        }
    }
    [[nodiscard]] Vs operator()(const Vs inputs) const {
        return (inputs - load_vector<Vs>(middle_.data())) * load_vector<Vs>(per_half_.data());
    }
    [[nodiscard]] float per_unit(const std::size_t input) const { return per_half_[input]; }

   private:
    alignas(64) Inputs middle_{};
    alignas(64) Inputs per_half_{};
};

// --- Networks ------------------------------------------------------------------------------------

[[nodiscard]] std::size_t padded(const std::size_t width) {
    return (width + width_step - 1U) / width_step * width_step;
}

// Hands out the weights of a model in the order of its file.
class WeightReader {
   public:
    explicit WeightReader(const Model& model) : rest_(model.weights) {}
    [[nodiscard]] std::span<const double> next(const std::size_t count) {
        const auto taken = rest_.first(count);
        rest_ = rest_.subspan(count);
        return taken;
    }

   private:
    std::span<const double> rest_;
};

// The boundary from a network with two hidden layers. Its seven outputs c describe the gap
// g(u) = g0(u) + u * sum of c[k] * T_k(2u - 1), where u is the square root of the time left as a
// share of the life, and T_k are Chebyshev polynomials.
template <std::size_t First, std::size_t Second>
class BoundaryNetwork final : public BoundarySource {
   public:
    explicit BoundaryNetwork(const Model& model)
        : corrects_guess_(model.form == Form::corrects_first_guess), scale_(model.inputs) {
        const std::vector<std::size_t>& widths = model.widths;
        WeightReader reader(model);
        const auto first_weights = reader.next(widths[1] * widths[0]);
        first_.set(first_weights, reader.next(widths[1]), widths[0]);
        const auto second_weights = reader.next(widths[2] * widths[1]);
        second_.set(second_weights, reader.next(widths[2]), widths[1]);
        const auto weights = reader.next(widths[3] * widths[2]);
        const auto constants = reader.next(widths[3]);

        // The sum over the polynomials is part of the last layer.
        std::vector<double> combined(moments * widths[2]);
        std::vector<double> combined_constants(moments);
        for (std::size_t moment = 0; moment < moments; ++moment) {
            const double u = price_rule<price_points>.left[moment];
            left_[moment] = static_cast<float>(u);
            per_left_[moment] = static_cast<float>(1.0 / u);
            double before = 1.0;
            double value = 1.0;
            for (std::size_t output = 0; output < widths[3]; ++output) {
                const double factor = u * value;
                for (std::size_t neuron = 0; neuron < widths[2]; ++neuron) {
                    combined[moment * widths[2] + neuron] +=
                        factor * weights[output * widths[2] + neuron];
                }
                combined_constants[moment] += factor * constants[output];
                const double next =
                    output == 0U ? 2.0 * u - 1.0 : 2.0 * (2.0 * u - 1.0) * value - before;
                before = std::exchange(value, next);
            }
        }
        last_.set(combined, combined_constants, widths[2]);
    }

    [[nodiscard]] int points() const override { return price_points; }

    void find(const Scaled& put, double* const gaps) const override {
        alignas(64) std::array<float, First> first;
        alignas(64) std::array<float, Second> second;
        alignas(64) Inputs inputs;
        alignas(64) std::array<float, moments> result;
        store_vector<Vs>(inputs.data(), scale_(boundary_inputs(put)));
        first_.apply(inputs.data(), first.data());
        activate<First>(first.data());
        second_.apply(first.data(), second.data());
        activate<Second>(second.data());
        last_.apply(second.data(), result.data());

        // The gap at expiry, for a network that has no first guess.
        const float expiry = corrects_guess_ || put.yield <= put.rate
                                 ? 0.0F
                                 : static_cast<float>(std::min(
                                       logarithm(put.yield / put.rate) * put.per_deviation, 30.0));
        for (std::size_t moment = 0; moment < moments; moment += elements<Vs>) {
            const Vs left = load_vector<Vs>(&left_[moment]);
            const Vs start = corrects_guess_
                                 ? FirstGuess<Vs>(put, left, load_vector<Vs>(&per_left_[moment]))
                                       .gaps(first_guess_steps)
                                 : (square_root(left * left + expiry * expiry) + expiry) * 0.5F;
            store_vector<Vs>(&result[moment], start + load_vector<Vs>(&result[moment]));
        }
        std::copy(result.begin(), result.end(), gaps);
    }

   private:
    bool corrects_guess_;
    InputScale scale_;
    Layer<4, First> first_;
    Layer<First, Second> second_;
    Layer<Second, moments> last_;
    alignas(64) std::array<float, moments> left_{};
    alignas(64) std::array<float, moments> per_left_{};
};

[[nodiscard]] std::shared_ptr<const BoundarySource> make_boundary_network(const Model& model) {
    using Source = std::shared_ptr<const BoundarySource>;
    const auto with_width = [](const std::size_t width, const auto& action) -> Source {
        switch (padded(width)) {
            case 16:
                return action(std::integral_constant<std::size_t, 16>{});
            case 32:
                return action(std::integral_constant<std::size_t, 32>{});
            case 48:
                return action(std::integral_constant<std::size_t, 48>{});
            case 64:
                return action(std::integral_constant<std::size_t, 64>{});
            default:
                throw std::runtime_error("this program cannot use layers of this width");
        }
    };
    return with_width(model.widths[1], [&](const auto first) -> Source {
        return with_width(model.widths[2], [&](const auto second) -> Source {
            return std::make_shared<
                BoundaryNetwork<decltype(first)::value, decltype(second)::value>>(model);
        });
    });
}

// A network with three hidden layers that gives the value of early exercise directly, as a share of
// an upper bound for it. It has the spot as an input.
class PremiumEngine final : public Engine {
   public:
    explicit PremiumEngine(const Model& model) : scale_(model.inputs) {
        const std::vector<std::size_t>& widths = model.widths;
        if (*std::max_element(widths.begin(), widths.end()) > width) {
            throw std::runtime_error("this program cannot use layers of this width");
        }
        WeightReader reader(model);
        const auto set = [&](auto& layer, const std::size_t number) {
            const auto weights = reader.next(widths[number + 1U] * widths[number]);
            layer.set(weights, reader.next(widths[number + 1U]), widths[number]);
        };
        set(first_, 0);
        set(second_, 1);
        set(third_, 2);
        set(last_, 3);
    }

    void forget() override {}

    [[nodiscard]] double price(const Contract& contract, const UnitPut& put) override {
        const Greeks held = european(put);
        return unit_value(contract) * (may_exercise_early(put)
                                           ? american<false>(put, held, put.volatility).price
                                           : held.price);
    }

    [[nodiscard]] Greeks greeks(const Contract& contract, const UnitPut& put) override {
        const Greeks held = european(put);
        if (!may_exercise_early(put)) {
            return from_unit_put(contract, held);
        }
        const auto [price, delta] = american<true>(put, held, put.volatility);
        const auto moved = [&](const double factor) {
            UnitPut other = put;
            other.volatility *= factor;
            return american<false>(other, european(other), other.volatility).price;
        };
        if (delta == exercised_delta) {
            return from_unit_put(contract, {price, delta, 0.0});
        }
        const double change = moved(1.0 + vega_step) - moved(1.0 - vega_step);
        return from_unit_put(contract, {price, delta, change / (2.0 * vega_step * put.volatility)});
    }

   private:
    static constexpr std::size_t width = 64;

    template <bool with_delta>
    [[nodiscard]] PriceAndDelta american(const UnitPut& put, const Greeks& held,
                                         const double volatility) const {
        const Scaled same = scaled(put.rate * put.maturity, put.yield * put.maturity,
                                   volatility * square_root(put.maturity));
        const double a = same.rate * same.per_deviation;
        const double difference = 10.0 * (a - same.yield * same.per_deviation);
        const Vs logs = logarithm(four(put.spot, 0.01 + a, asinh_factor(difference),
                                       0.02 + same.deviation, 1.0F)) *
                        four(same.per_deviation, 1.0, difference < 0.0 ? -1.0 : 1.0, 1.0, 0.0F);
        alignas(64) Inputs inputs;
        store_vector<Vs>(inputs.data(), scale_(logs));

        // `slopes` is how fast everything changes with the first input.
        alignas(64) std::array<float, width> values;
        alignas(64) std::array<float, width> next;
        alignas(64) std::array<float, width> slopes;
        alignas(64) std::array<float, width> next_slopes;
        alignas(64) constexpr Inputs first_input{1.0F};
        const auto advance = [&](const auto& layer, const float* const from,
                                 const float* const from_slopes) {
            layer.apply(from, next.data());
            if constexpr (with_delta) {
                layer.apply(from_slopes, next_slopes.data(), false);
                activate<width>(next.data(), next_slopes.data());
                slopes = next_slopes;
            } else {
                activate<width>(next.data());
            }
            values = next;
        };
        advance(first_, inputs.data(), first_input.data());
        advance(second_, values.data(), slopes.data());
        advance(third_, values.data(), slopes.data());
        alignas(64) std::array<float, width_step> result;
        last_.apply(values.data(), result.data());

        const double lost_yield =
            std::max(exponential(-same.yield) - 1.0, 0.0);  // only with a negative yield
        const double bound = 1.0 - exponential(-same.rate) + put.spot * lost_yield;
        const PriceAndDelta exercise{1.0 - put.spot, exercised_delta};
        PriceAndDelta waiting{held.price, held.delta};
        if (result[0] > 0.0F) {
            waiting.price += bound * result[0];
            if constexpr (with_delta) {
                alignas(64) std::array<float, width_step> result_slope;
                last_.apply(slopes.data(), result_slope.data(), false);
                waiting.delta += lost_yield * result[0] + bound * result_slope[0] *
                                                              scale_.per_unit(0) *
                                                              same.per_deviation / put.spot;
            }
        }
        return waiting.price > exercise.price ? waiting : exercise;
    }

    InputScale scale_;
    Layer<4, width> first_;
    Layer<width, width> second_;
    Layer<width, width> third_;
    Layer<width, width_step> last_;  // the first output counts
};

// --- The trained range ---------------------------------------------------------------------------

// The price needs only rate * maturity, yield * maturity, and volatility * sqrt(maturity). So a
// contract is covered if some box of the training data contains a contract with the same three
// numbers. That is the case if a maturity exists that puts all of its inputs into their intervals.
class TrainedRange {
   public:
    TrainedRange(const Model& model)
        : largest_deviation_(model.form == Form::premium ? model.largest_deviation : 1e300) {
        const std::size_t count = (model.trained.size() + lanes - 1U) / lanes * lanes;
        for (std::size_t index = 0; index < count; ++index) {
            // The last box fills the last vector.
            const TrainedBox& box = model.trained[std::min(index, model.trained.size() - 1U)];
            const bool put = box.type == dp::OptionType::put;
            shortest_.push_back(box.maturity.low * (1.0 - tolerance));
            longest_.push_back(box.maturity.high * (1.0 + tolerance));
            const double high = box.volatility.high * (1.0 + tolerance);
            const double low = box.volatility.low * (1.0 - tolerance);
            per_highest_variance_.push_back(1.0 / (high * high));
            per_lowest_variance_.push_back(1.0 / (low * low));
            // As in unit_put.hpp, a call becomes a put with rate and yield, and spot and strike,
            // swapped.
            rate_.add(put ? box.rate : box.yield);
            yield_.add(put ? box.yield : box.rate);
            const auto [least, most] = box.log_moneyness;
            // Only a network that has the spot as an input depends on it.
            const bool any = model.form != Form::premium;
            lowest_moneyness_.push_back(any ? -1e300 : (put ? least : -most) - tolerance);
            highest_moneyness_.push_back(any ? 1e300 : (put ? most : -least) + tolerance);
        }
    }

    [[nodiscard]] bool contains(const UnitPut& put) const {
        const double rate = put.rate * put.maturity;
        const double yield = put.yield * put.maturity;
        const double variance = put.volatility * put.volatility * put.maturity;
        const double log_spot = largest_deviation_ < 1e300 ? logarithm(put.spot) : 0.0;
        if (log_spot * log_spot >
            largest_deviation_ * largest_deviation_ * variance * (1.0 + tolerance)) {
            return false;
        }
        bool found = false;
        for (std::size_t box = 0; box < shortest_.size(); box += lanes) {
            const Vd shortest = maximum(
                maximum(load(&shortest_[box]), load(&per_highest_variance_[box]) * variance),
                maximum(rate_.shortest(box, rate), yield_.shortest(box, yield)));
            const Vd longest =
                minimum(minimum(load(&longest_[box]), load(&per_lowest_variance_[box]) * variance),
                        minimum(rate_.longest(box, rate), yield_.longest(box, yield)));
            const Vd outside =
                maximum(shortest - longest, maximum(load(&lowest_moneyness_[box]) - log_spot,
                                                    log_spot - load(&highest_moneyness_[box])));
            alignas(64) std::array<double, lanes> values;
            store(values.data(), outside);
            for (const double value : values) {
                found = found || value <= 0.0;
            }
        }
        return found;
    }

   private:
    // Rounding must not move a contract on the edge of a box out of it.
    static constexpr double tolerance = 1e-9;

    // The maturities at which `product / maturity` is in the interval of a rate. Each end of the
    // interval gives a shortest or a longest maturity, depending on its sign.
    class Rates {
       public:
        void add(const Interval& interval) {
            // Moved a little, the ends are never zero.
            const double low = interval.low == 0.0 ? -tolerance : interval.low - tolerance;
            const double high = interval.high == 0.0 ? tolerance : interval.high + tolerance;
            above_[0].push_back(high > 0.0 ? 1.0 / high : 0.0);
            above_[1].push_back(low < 0.0 ? 1.0 / low : 0.0);
            below_[0].push_back(high < 0.0 ? 1.0 / high : 0.0);
            below_[1].push_back(low > 0.0 ? 1.0 / low : 0.0);
            free_[0].push_back(high < 0.0 ? 0.0 : 1e300);
            free_[1].push_back(low > 0.0 ? 0.0 : 1e300);
        }
        [[nodiscard]] Vd shortest(const std::size_t box, const double product) const {
            return maximum(load(&above_[0][box]) * product, load(&above_[1][box]) * product);
        }
        [[nodiscard]] Vd longest(const std::size_t box, const double product) const {
            return minimum(load(&below_[0][box]) * product + load(&free_[0][box]),
                           load(&below_[1][box]) * product + load(&free_[1][box]));
        }

       private:
        std::array<AlignedDoubles, 2> above_;
        std::array<AlignedDoubles, 2> below_;
        std::array<AlignedDoubles, 2> free_;
    };

    double largest_deviation_;
    AlignedDoubles shortest_;
    AlignedDoubles longest_;
    AlignedDoubles per_highest_variance_;
    AlignedDoubles per_lowest_variance_;
    AlignedDoubles lowest_moneyness_;
    AlignedDoubles highest_moneyness_;
    Rates rate_;
    Rates yield_;
};

[[nodiscard]] std::unique_ptr<Engine> make_engine(const Model& model) {
    if (model.form == Form::premium) {
        return std::make_unique<PremiumEngine>(model);
    }
    return std::make_unique<FormulaEngine<price_points>>(make_boundary_network(model),
                                                         known_error_reach);
}

}  // namespace

class NetworkPricer::Implementation {
   public:
    explicit Implementation(const Model& model)
        : range_(model),
          network_(make_engine(model)),
          alo_(fallback),
          weights_(model.weights.size()) {}

    [[nodiscard]] bool covers(const UnitPut& put) const {
        return !may_exercise_early(put) || range_.contains(put);
    }
    [[nodiscard]] std::size_t weights() const { return weights_; }

    // `with_network` prices one contract, and `with_alo` a list. All contracts outside the trained
    // range are in one list, so that ALO solves the boundary of a chain once.
    template <class Result, class WithNetwork, class WithAlo>
    void run(const std::span<const Contract> contracts, Result* const results,
             const WithNetwork& with_network, const WithAlo& with_alo) {
        network_->forget();
        outside_.clear();
        places_.clear();
        for (std::size_t index = 0; index < contracts.size(); ++index) {
            const UnitPut put = unit_put(contracts[index]);
            if (covers(put)) {
                results[index] = with_network(*network_, contracts[index], put);
            } else {
                outside_.push_back(contracts[index]);
                places_.push_back(index);
            }
        }
        if (!outside_.empty()) {
            std::vector<Result> found(outside_.size());
            with_alo(alo_, outside_, found.data());
            for (std::size_t index = 0; index < found.size(); ++index) {
                results[places_[index]] = found[index];
            }
        }
    }

   private:
    TrainedRange range_;
    std::unique_ptr<Engine> network_;
    AloPricer alo_;
    std::size_t weights_;
    std::vector<Contract> outside_;
    std::vector<std::size_t> places_;
};

NetworkPricer::NetworkPricer(const std::filesystem::path& folder) {
    const Model model = read_model(folder);
    implementation_ = std::make_unique<Implementation>(model);
    std::vector<Greeks> results(model.test_contracts.size());
    try {
        greeks(model.test_contracts, results.data());
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error(std::string("a test vector has a bad contract: ") + error.what());
    }
    for (std::size_t index = 0; index < results.size(); ++index) {
        if (!covers(model.test_contracts[index])) {
            throw std::runtime_error("a test vector is outside the trained range");
        }
        const auto& input = model.test_contracts[index].input;
        const double carry = exponential(-input.dividend_yield * input.maturity);
        const auto& [price, delta, vega] = model.test_results[index];
        if (!(std::abs(results[index].price - price) <=
                  model_tolerance.price * input.spot * carry &&
              std::abs(results[index].delta - delta) <= model_tolerance.delta * carry &&
              std::abs(results[index].vega - vega) <= model_tolerance.vega * input.spot * carry)) {
            throw std::runtime_error(
                "the model gives other results here than in Python, first at "
                "test vector " +
                std::to_string(index + 1U));
        }
    }
}

NetworkPricer::NetworkPricer(NetworkPricer&&) noexcept = default;
NetworkPricer& NetworkPricer::operator=(NetworkPricer&&) noexcept = default;
NetworkPricer::~NetworkPricer() = default;

void NetworkPricer::price(const std::span<const Contract> contracts, double* const prices) {
    implementation_->run(
        contracts, prices,
        [](Engine& network, const Contract& contract, const UnitPut& put) {
            return network.price(contract, put);
        },
        [](AloPricer& alo, const std::vector<Contract>& others, double* const results) {
            alo.price(others, results);
        });
}

void NetworkPricer::greeks(const std::span<const Contract> contracts, Greeks* const results) {
    implementation_->run(
        contracts, results,
        [](Engine& network, const Contract& contract, const UnitPut& put) {
            return network.greeks(contract, put);
        },
        [](AloPricer& alo, const std::vector<Contract>& others, Greeks* const found) {
            alo.greeks(others, found);
        });
}

bool NetworkPricer::covers(const Contract& contract) const {
    return implementation_->covers(unit_put(contract));
}

std::size_t NetworkPricer::weights() const { return implementation_->weights(); }

}  // namespace dp::fast
