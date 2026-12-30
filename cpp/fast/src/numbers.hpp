#pragma once

#include <array>
#include <cstddef>
#include <type_traits>

#include "jet.hpp"

// The number types of the pricers for stocks with cash dividends.
namespace dp::fast {

// Without Greeks, a number is a plain one. With them, it carries its derivatives in the rate and
// the volatility, in this order, and in ln(spot) if it depends on the spot. Many numbers depend on
// the rate alone.
//
// Most of theta follows from the other Greeks. The rest comes from how the boundary changes from
// day to day. Only the first period has such changes. A dated number has them, too, per year.
inline constexpr int greek_inputs = 2;
inline constexpr std::size_t date_input = 2;

template <bool greeks, class V>
using RateNumber = std::conditional_t<greeks, Jet<V, 0, 1>, V>;
template <bool greeks, class V>
using Number = std::conditional_t<greeks, Jet<V, 0, greek_inputs>, V>;
template <bool greeks, class V>
using SpotNumber = std::conditional_t<greeks, Jet<V, 2, greek_inputs>, V>;
template <bool greeks, class V>
using DatedNumber = std::conditional_t<greeks, Jet<V, 0, greek_inputs + 1>, V>;
template <bool greeks, class V>
using DatedSpotNumber = std::conditional_t<greeks, Jet<V, 2, greek_inputs + 1>, V>;

// A dated number without its change from day to day.
[[nodiscard]] inline float undated(const float x) { return x; }
[[nodiscard]] inline SpotNumber<true, float> undated(const DatedSpotNumber<true, float>& x) {
    return {x.value, x.spot, {x.others[0], x.others[1]}};
}

// A number without its derivative in the volatility, which has to be zero.
[[nodiscard]] inline Wide of_rate(const Wide x) { return x; }
[[nodiscard]] inline Jet<Wide, 0, 1> of_rate(const Jet<Wide, 0, greek_inputs>& x) {
    return {x.value, {}, {x.others[0]}};
}

// The volatility of the option in each place.
template <bool greeks>
struct Volatility {
    explicit Volatility(const Wide volatility) : value(volatility), per(reciprocal(volatility)) {}
    Volatility(const Wide volatility, const Wide per_volatility)
        : value(volatility), per(per_volatility) {}

    // A number times the volatility, or divided by it.
    template <class T>
    [[nodiscard, gnu::always_inline]] Number<greeks, Wide> times(const T& x) const {
        if constexpr (greeks) {
            auto y = as<Number<greeks, Wide>>(value * x);
            y.others[1] += jet::value(x);
            return y;
        } else {
            return value * x;
        }
    }
    template <class T>
    [[nodiscard, gnu::always_inline]] Number<greeks, Wide> over(const T& x) const {
        if constexpr (greeks) {
            auto y = as<Number<greeks, Wide>>(per * x);
            y.others[1] -= per * y.value;
            return y;
        } else {
            return per * x;
        }
    }

    Wide value;
    Wide per;  // its reciprocal
};

// The value of a number, which can be changed.
template <class T>
[[nodiscard]] inline auto& value_in(T& x) {
    if constexpr (jet::TraitsOf<T>::jet) {
        return x.value;
    } else {
        return x;
    }
}

// Sixteen numbers in memory, from which each can be read alone.
template <class V>
class Row {
   public:
    static constexpr int inputs = jet::TraitsOf<V>::others;
    using Scalar = std::conditional_t<(inputs > 0), Jet<float, 0, inputs>, float>;

    Row() = default;
    explicit Row(const V& numbers) { set(numbers); }

    void set(const V& numbers) {
        store_vector<Wide>(parts_[0].data(), jet::value(numbers));
        if constexpr (inputs > 0) {
            jet::each<inputs>([&](const auto i) {
                store_vector<Wide>(parts_[i + 1U].data(), numbers.others[i]);
            });
        }
    }
    [[nodiscard]] Scalar operator[](const std::size_t place) const {
        if constexpr (inputs > 0) {
            Scalar result;
            result.value = parts_[0][place];
            jet::each<inputs>([&](const auto i) { result.others[i] = parts_[i + 1U][place]; });
            return result;
        } else {
            return parts_[0][place];
        }
    }
    // The values, or one of the derivatives from 1 on.
    [[nodiscard]] const float* part(const std::size_t which) const { return parts_[which].data(); }

   private:
    alignas(64) std::array<std::array<float, wide>, 1U + static_cast<std::size_t>(inputs)> parts_{};
};

}  // namespace dp::fast
