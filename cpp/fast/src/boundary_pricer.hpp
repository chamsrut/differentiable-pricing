#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <numbers>
#include <span>
#include <utility>

#include "dp/fast/boundary.hpp"
#include "dp/fast/math.hpp"
#include "dp/fast/simd.hpp"
#include "quick_math.hpp"
#include "unit_put.hpp"

// The price formula behind dp/fast/boundary.hpp.
namespace dp::fast {

// The points of the integral, and one more for the European price, which has the same form. As in
// alo.hpp, s = sin(theta)^2 is the time from now, so that the integrand is smooth at both ends.
template <int Points>
struct PriceRule {
    static constexpr std::size_t size = Points + 1;
    static_assert(size % 8U == 0U, "the points must fill whole vectors");

    alignas(64) std::array<double, size> root{};       // sqrt(s)
    alignas(64) std::array<double, size> per_root{};   // its inverse
    alignas(64) std::array<double, size> time{};       // s
    alignas(64) std::array<double, size> accrual{};    // ds, or zero for the European price
    alignas(64) std::array<double, size> principal{};  // one for the European price
    alignas(
        64) std::array<double, size> steepness{};  // 1 / sqrt(s), or zero for the European price
    // The square root of the time left, where the boundary is needed. The last one is now.
    alignas(64) std::array<double, size> left{};

    PriceRule() {
        const GaussLegendre rule = gauss_legendre(Points);
        for (std::size_t point = 0; point < Points; ++point) {
            const double angle = std::numbers::pi / 4.0 * (1.0 + rule.nodes[point]);
            root[point] = sine(angle);
            left[point] = cosine(angle);
            accrual[point] =
                rule.weights[point] * std::numbers::pi / 2.0 * root[point] * left[point];
            steepness[point] = 1.0 / root[point];
        }
        root[Points] = left[Points] = principal[Points] = 1.0;
        for (std::size_t point = 0; point < size; ++point) {
            per_root[point] = 1.0 / root[point];
            time[point] = root[point] * root[point];
        }
    }
};

template <int Points>
inline const PriceRule<Points> price_rule;

// Relative change of the volatility behind the vega.
inline constexpr double vega_step = 0.01;

struct PriceAndDelta {
    double price;
    double delta;
};

// Only a put that is worth no more than its exercise value gets exactly this delta. Its vega is 0.
inline constexpr double exercised_delta = -1.0;

// Prices puts with one boundary at any spot.
template <int Points>
class BoundaryFormula {
   public:
    static constexpr std::size_t size = PriceRule<Points>::size;

    // `gaps` holds ln(strike / boundary) in standard deviations at every time of the rule.
    void set(const Scaled& put, const double* const gaps, const double reach) {
        const PriceRule<Points>& rule = price_rule<Points>;
        put_ = put;
        now_ = gaps[Points];
        reach_ = reach;
        error_is_known_ = false;
        for (std::size_t point = 0; point < size; point += lanes) {
            const Vd time = load(&rule.time[point]);
            const Vd accrual = load(&rule.accrual[point]);
            const Vd principal = load(&rule.principal[point]);
            store(&offset_[point], load(gaps + point) * load(&rule.steepness[point]) +
                                       load(&rule.root[point]) * put.drift);
            store(&strike_[point], (accrual * put.rate + principal) * discount(time, put.rate));
            store(&stock_[point], (accrual * put.yield + principal) * discount(time, put.yield));
        }
    }

    // The price, and its slope in the spot if asked for. Never less than the European price or the
    // value of exercising.
    template <bool with_delta>
    [[nodiscard]] PriceAndDelta price(const double spot, const double log_spot) {
        const PriceAndDelta exercise{1.0 - spot, exercised_delta};
        const double distance = log_spot * put_.per_deviation;
        const double above = distance + now_;
        if (above <= 0.0) {
            return exercise;
        }
        Held held = hold<with_delta>(spot, distance);
        if (above < reach_) {
            subtract_known_error<with_delta>(held.american, above / reach_, spot);
        }
        const PriceAndDelta waiting =
            held.american.price > held.european.price ? held.american : held.european;
        return waiting.price > exercise.price ? waiting : exercise;
    }

    // The error of the formula at the boundary, where the price is the value of exercising and its
    // slope is -1.
    [[nodiscard]] PriceAndDelta error_at_boundary() {
        if (!error_is_known_) {
            boundary_ = exponential(-now_ * put_.deviation);
            const PriceAndDelta held = hold<true>(boundary_, -now_).american;
            error_ = {held.price - (1.0 - boundary_), held.delta + 1.0};
            error_is_known_ = true;
        }
        return error_;
    }

   private:
    struct Held {
        PriceAndDelta american;
        PriceAndDelta european;
    };

    [[nodiscard]] static Vd discount(const Vd time, const double rate) {
        return quick_exponential(
            minimum(maximum(time * -rate, constant<Vd>(-700.0)), constant<Vd>(700.0)));
    }

    // The formula itself. `distance` is ln(spot / strike) in standard deviations.
    template <bool with_delta>
    [[nodiscard]] Held hold(const double spot, const double distance) const {
        const PriceRule<Points>& rule = price_rule<Points>;
        Vd price{};
        Vd slope{};
        Vd last_price{};
        Vd last_slope{};
        for (std::size_t point = 0; point < size; point += lanes) {
            const Vd per_root = load(&rule.per_root[point]);
            const Vd above = per_root * distance + load(&offset_[point]);
            const Vd interest = load(&strike_[point]);
            const Vd dividends = load(&stock_[point]) * spot;
            const auto strike = quick_normal(Vd{} - above);
            const auto stock =
                quick_normal(Vd{} - above - load(&rule.root[point]) * put_.deviation);
            last_price = interest * strike.cdf - dividends * stock.cdf;
            price += last_price;
            if constexpr (with_delta) {
                last_slope = (dividends * stock.pdf - interest * strike.pdf) * per_root *
                                 put_.per_deviation -
                             dividends * stock.cdf;
                slope += last_slope;
            }
        }
        const double per_spot = with_delta ? 1.0 / spot : 0.0;
        return {{sum(price), sum(slope) * per_spot},
                {last_price[lanes - 1], last_slope[lanes - 1] * per_spot}};
    }

    // With the distance h as a fraction of the reach, this subtracts the cubic that has the error's
    // value and slope at h = 0 and is flat and zero at h = 1.
    template <bool with_delta>
    void subtract_known_error(PriceAndDelta& held, const double h, const double spot) {
        const auto [price_error, slope_error] = error_at_boundary();
        const double width = reach_ * put_.deviation;
        const double per_reach = slope_error * boundary_ * width;
        const double fade = 1.0 - h;
        held.price -= fade * fade * (price_error * (1.0 + 2.0 * h) + per_reach * h);
        if constexpr (with_delta) {
            held.delta -=
                fade * (per_reach * (1.0 - 3.0 * h) - price_error * 6.0 * h) / (width * spot);
        }
    }

    Scaled put_{};
    double now_{};
    double reach_{};
    double boundary_{};      // now, set together with the error
    PriceAndDelta error_{};  // at the boundary
    bool error_is_known_{false};
    // One entry per price point: what it adds to the distance, and the weights of the strike and of
    // the stock.
    alignas(64) std::array<double, size> offset_{};
    alignas(64) std::array<double, size> strike_{};
    alignas(64) std::array<double, size> stock_{};
};

// Prices contracts one after another and may keep something from one to the next.
class BoundaryPricer::Engine {
   public:
    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    virtual ~Engine() = default;

    // Called before every list. Without it, timing one contract again and again would leave out its
    // boundary.
    virtual void forget() = 0;
    // `put` is the contract as a unit put.
    [[nodiscard]] virtual double price(const Contract& contract, const UnitPut& put) = 0;
    [[nodiscard]] virtual Greeks greeks(const Contract& contract, const UnitPut& put) = 0;
};

template <int Points>
class FormulaEngine final : public BoundaryPricer::Engine {
   public:
    FormulaEngine(std::shared_ptr<const BoundarySource> source, const double reach)
        : source_(std::move(source)), reach_(reach) {}

    void forget() override {
        for (Kept& kept : kept_) {
            kept.maturity = 0.0;
        }
    }

    [[nodiscard]] double price(const Contract& contract, const UnitPut& put) override {
        if (!may_exercise_early(put)) {
            return unit_value(contract) * european(put).price;
        }
        const double log_spot = logarithm(put.spot);
        return unit_value(contract) *
               boundary(0, contract, put, 1.0).template price<false>(put.spot, log_spot).price;
    }

    [[nodiscard]] Greeks greeks(const Contract& contract, const UnitPut& put) override {
        if (!may_exercise_early(put)) {
            return from_unit_put(contract, european(put));
        }
        const double log_spot = logarithm(put.spot);
        const auto [price, delta] =
            boundary(0, contract, put, 1.0).template price<true>(put.spot, log_spot);
        if (delta == exercised_delta) {
            return from_unit_put(contract, {price, delta, 0.0});
        }
        const auto moved = [&](const std::size_t slot, const double factor) {
            return boundary(slot, contract, put, factor)
                .template price<false>(put.spot, log_spot)
                .price;
        };
        const double up = moved(1, 1.0 + vega_step);
        const double down = moved(2, 1.0 - vega_step);
        return from_unit_put(contract,
                             {price, delta, (up - down) / (2.0 * vega_step * put.volatility)});
    }

   private:
    struct Kept {
        double maturity{0.0};  // zero until a boundary is kept
        double rate{};
        double yield{};
        double volatility{};
        BoundaryFormula<Points> formula{};
    };

    [[nodiscard]] BoundaryFormula<Points>& boundary(const std::size_t slot,
                                                    const Contract& contract, const UnitPut& put,
                                                    const double factor) {
        Kept& kept = kept_[contract.type == dp::OptionType::put ? slot : slot + 3U];
        if (kept.maturity != put.maturity || kept.rate != put.rate || kept.yield != put.yield ||
            kept.volatility != put.volatility) {
            const Scaled same = scaled(put.rate * put.maturity, put.yield * put.maturity,
                                       put.volatility * factor * square_root(put.maturity));
            alignas(64) std::array<double, BoundaryFormula<Points>::size> gaps;
            source_->find(same, gaps.data());
            kept.maturity = put.maturity;
            kept.rate = put.rate;
            kept.yield = put.yield;
            kept.volatility = put.volatility;
            kept.formula.set(same, gaps.data(), reach_);
        }
        return kept.formula;
    }

    std::shared_ptr<const BoundarySource> source_;
    double reach_;
    std::array<Kept, 6> kept_{};  // put and call, at the volatility and changed both ways
};

}  // namespace dp::fast
