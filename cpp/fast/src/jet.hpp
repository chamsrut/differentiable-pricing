#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "wide_math.hpp"

// Numbers that carry their exact derivatives through a computation, for the Greeks.
//
// A Jet holds a value, up to two derivatives in ln(spot), and the first derivatives in some other
// inputs. Every operation applies the chain rule. Most numbers in a pricer do not depend on the
// spot, and many depend on one of the other inputs only. So a Jet may leave derivatives out, and
// nothing is computed for them.
//
// A formula that is written for any number type runs with plain vectors for a price, and with Jets
// for a price and all its Greeks.
namespace dp::fast {

template <class V, int Spot, int Others>
struct Jet {
    using Value = V;
    V value{};
    std::array<V, Spot> spot{};
    std::array<V, Others> others{};
};

namespace jet {

template <class T>
struct Traits {
    static constexpr bool jet = false;
    static constexpr int spot = 0;
    static constexpr int others = 0;
    using Value = T;
};
template <class V, int S, int O>
struct Traits<Jet<V, S, O>> {
    static constexpr bool jet = true;
    static constexpr int spot = S;
    static constexpr int others = O;
    using Value = V;
};
template <class T>
using TraitsOf = Traits<std::remove_cvref_t<T>>;

// Calls f(0), f(1), and so on, each with a constant that the compiler knows.
template <class F, std::size_t... Index>
constexpr void each(std::index_sequence<Index...>, const F& f) {
    (f(std::integral_constant<std::size_t, Index>{}), ...);
}
template <int Count, class F>
[[gnu::always_inline]] constexpr void each(const F& f) {
    each(std::make_index_sequence<static_cast<std::size_t>(Count)>{}, f);
}

// --- Derivatives that a number does not have -----------------------------------------------------

struct None {};
template <class T>
inline constexpr bool is_none = std::is_same_v<std::remove_cvref_t<T>, None>;

template <class A, class B>
[[nodiscard]] constexpr auto add(const A& a, const B& b) {
    if constexpr (is_none<A>) {
        return b;
    } else if constexpr (is_none<B>) {
        return a;
    } else {
        return a + b;
    }
}
template <class A, class B>
[[nodiscard]] constexpr auto multiply(const A& a, const B& b) {
    if constexpr (is_none<A> || is_none<B>) {
        return None{};
    } else {
        return a * b;
    }
}
template <class V, class A>
[[nodiscard]] constexpr V filled(const A& a) {
    if constexpr (is_none<A>) {
        return V{};
    } else {
        return V{} + a;
    }
}

// --- The parts of a number -----------------------------------------------------------------------

template <class T>
[[nodiscard]] constexpr auto value(const T& x) {
    if constexpr (TraitsOf<T>::jet) {
        return x.value;
    } else {
        return x;
    }
}
template <std::size_t Order, class T>
[[nodiscard]] constexpr auto spot(const T& x) {
    if constexpr (static_cast<int>(Order) < TraitsOf<T>::spot) {
        return x.spot[Order];
    } else {
        return None{};
    }
}
template <std::size_t Index, class T>
[[nodiscard]] constexpr auto other(const T& x) {
    if constexpr (static_cast<int>(Index) < TraitsOf<T>::others) {
        return x.others[Index];
    } else {
        return None{};
    }
}

// What an operation returns: every derivative that one of its operands has, in the longer vectors.
template <class A, class B>
using Wider =
    std::conditional_t<(sizeof(typename TraitsOf<A>::Value) >= sizeof(typename TraitsOf<B>::Value)),
                       typename TraitsOf<A>::Value, typename TraitsOf<B>::Value>;
template <class A, class B>
using Result = Jet<Wider<A, B>, std::max(TraitsOf<A>::spot, TraitsOf<B>::spot),
                   std::max(TraitsOf<A>::others, TraitsOf<B>::others)>;
template <class A, class B>
concept Operands = (TraitsOf<A>::jet || TraitsOf<B>::jet);

// f(x), from f and its first two derivatives at the value of x.
template <class T, class V>
[[nodiscard]] constexpr auto chain(const T& x, const V f, const V first, const V second) {
    if constexpr (TraitsOf<T>::jet) {
        T result;
        result.value = f;
        if constexpr (TraitsOf<T>::spot > 0) {
            result.spot[0] = first * x.spot[0];
        }
        if constexpr (TraitsOf<T>::spot > 1) {
            result.spot[1] = first * x.spot[1] + second * x.spot[0] * x.spot[0];
        }
        each<TraitsOf<T>::others>([&](const auto i) { result.others[i] = first * x.others[i]; });
        return result;
    } else {
        return f;
    }
}

}  // namespace jet

// --- Arithmetic ----------------------------------------------------------------------------------

template <class A, class B>
    requires jet::Operands<A, B>
[[nodiscard]] constexpr auto operator*(const A& a, const B& b) {
    using R = jet::Result<A, B>;
    using V = typename R::Value;
    R result;
    result.value = jet::value(a) * jet::value(b);
    if constexpr (jet::TraitsOf<R>::spot > 0) {
        result.spot[0] = jet::filled<V>(jet::add(jet::multiply(jet::spot<0>(a), jet::value(b)),
                                                 jet::multiply(jet::value(a), jet::spot<0>(b))));
    }
    if constexpr (jet::TraitsOf<R>::spot > 1) {
        const auto cross = jet::multiply(jet::spot<0>(a), jet::spot<0>(b));
        result.spot[1] =
            jet::filled<V>(jet::add(jet::add(jet::multiply(jet::spot<1>(a), jet::value(b)),
                                             jet::multiply(jet::value(a), jet::spot<1>(b))),
                                    jet::add(cross, cross)));
    }
    jet::each<jet::TraitsOf<R>::others>([&](const auto i) {
        result.others[i] = jet::filled<V>(jet::add(jet::multiply(jet::other<i>(a), jet::value(b)),
                                                   jet::multiply(jet::value(a), jet::other<i>(b))));
    });
    return result;
}

template <class A, class B>
    requires jet::Operands<A, B>
[[nodiscard]] constexpr auto operator+(const A& a, const B& b) {
    using R = jet::Result<A, B>;
    using V = typename R::Value;
    R result;
    result.value = jet::value(a) + jet::value(b);
    jet::each<jet::TraitsOf<R>::spot>([&](const auto i) {
        result.spot[i] = jet::filled<V>(jet::add(jet::spot<i>(a), jet::spot<i>(b)));
    });
    jet::each<jet::TraitsOf<R>::others>([&](const auto i) {
        result.others[i] = jet::filled<V>(jet::add(jet::other<i>(a), jet::other<i>(b)));
    });
    return result;
}

template <class V, int S, int O>
[[nodiscard]] constexpr auto operator-(const Jet<V, S, O>& a) {
    Jet<V, S, O> result;
    result.value = -a.value;
    jet::each<S>([&](const auto i) { result.spot[i] = -a.spot[i]; });
    jet::each<O>([&](const auto i) { result.others[i] = -a.others[i]; });
    return result;
}

template <class A, class B>
    requires jet::Operands<A, B>
[[nodiscard]] constexpr auto operator-(const A& a, const B& b) {
    return a + (-b);
}

// --- Functions -----------------------------------------------------------------------------------

template <class V, int S, int O>
[[nodiscard]] inline auto reciprocal(const Jet<V, S, O>& x) {
    const V f = reciprocal(x.value);
    const V first = -(f * f);
    return jet::chain(x, f, first, V(first * f * -2.0F));
}
template <class V, int S, int O>
[[nodiscard]] inline auto square_root(const Jet<V, S, O>& x) {
    const V per_root = reciprocal_root(x.value);
    const V first = per_root * 0.5F;
    return jet::chain(x, V(x.value * per_root), first, V(first * per_root * per_root * -0.5F));
}
template <class V, int S, int O>
[[nodiscard]] inline auto reciprocal_root(const Jet<V, S, O>& x) {
    const V f = reciprocal_root(x.value);
    const V square = f * f;
    return jet::chain(x, f, V(f * square * -0.5F), V(f * square * square * 0.75F));
}
template <int S, int O>
[[nodiscard]] inline auto quick_exponential(const Jet<Wide, S, O>& x) {
    const Wide f = quick_exponential(x.value);
    return jet::chain(x, f, f, f);
}
template <int S, int O>
[[nodiscard]] inline auto falling_exponential(const Jet<Wide, S, O>& x) {
    const Wide f = falling_exponential(x.value);
    return jet::chain(x, f, f, f);
}
template <int S, int O>
[[nodiscard]] inline auto quick_logarithm(const Jet<Wide, S, O>& x) {
    const Wide first = reciprocal(x.value);
    return jet::chain(x, quick_logarithm(x.value), first, Wide(-(first * first)));
}
template <int S, int O>
[[nodiscard]] inline auto cumulative(const Jet<Wide, S, O>& x) {
    const Normal<Wide> at = quick_normal(x.value);
    return jet::chain(x, at.cdf, at.pdf, Wide(-(x.value * at.pdf)));
}
template <int S, int O>
[[nodiscard]] inline auto density(const Jet<Wide, S, O>& x) {
    const Wide f = density(x.value);
    return jet::chain(x, f, Wide(-(x.value * f)), Wide((x.value * x.value - 1.0F) * f));
}

// The smaller and the larger of a number and a limit. At the limit, all derivatives are zero.
template <class T, class V>
[[nodiscard]] inline T at_most(const T& x, const V limit) {
    if constexpr (jet::TraitsOf<T>::jet) {
        T result;
        const auto inside = x.value < limit;
        result.value = inside ? x.value : limit;
        jet::each<jet::TraitsOf<T>::spot>(
            [&](const auto i) { result.spot[i] = inside ? x.spot[i] : V{}; });
        jet::each<jet::TraitsOf<T>::others>(
            [&](const auto i) { result.others[i] = inside ? x.others[i] : V{}; });
        return result;
    } else {
        return x < limit ? x : limit;
    }
}
template <class T, class V>
[[nodiscard]] inline T at_least(const T& x, const V limit) {
    return -at_most(T(-x), V(-limit));
}

// The number as a type with more derivatives, which are zero, or with the same number in every
// place.
template <class T, class U>
[[nodiscard]] inline T as(const U& x) {
    if constexpr (jet::TraitsOf<T>::jet) {
        using V = typename jet::TraitsOf<T>::Value;
        static_assert(jet::TraitsOf<U>::spot <= jet::TraitsOf<T>::spot &&
                      jet::TraitsOf<U>::others <= jet::TraitsOf<T>::others);
        T result;
        result.value = V{} + jet::value(x);
        jet::each<jet::TraitsOf<T>::spot>(
            [&](const auto i) { result.spot[i] = jet::filled<V>(jet::spot<i>(x)); });
        jet::each<jet::TraitsOf<T>::others>(
            [&](const auto i) { result.others[i] = jet::filled<V>(jet::other<i>(x)); });
        return result;
    } else {
        return T{} + x;
    }
}

// --- Vectors of such numbers ---------------------------------------------------------------------

// Applies a function to the value and to every derivative. It must be linear.
template <class T, class F>
[[nodiscard]] inline auto part_by_part(const T& x, const F& f) {
    if constexpr (jet::TraitsOf<T>::jet) {
        Jet<decltype(f(x.value)), jet::TraitsOf<T>::spot, jet::TraitsOf<T>::others> result;
        result.value = f(x.value);
        jet::each<jet::TraitsOf<T>::spot>([&](const auto i) { result.spot[i] = f(x.spot[i]); });
        jet::each<jet::TraitsOf<T>::others>(
            [&](const auto i) { result.others[i] = f(x.others[i]); });
        return result;
    } else {
        return f(x);
    }
}
template <class T>
[[nodiscard]] inline auto total(const T& x) {
    return part_by_part(x, [](const Wide part) { return sum(part); });
}
// The number in one place.
template <class T>
[[nodiscard]] inline auto at_place(const T& x, const std::size_t place) {
    return part_by_part(x, [&](const Wide part) { return part[place]; });
}
// In every place, the number in the place that `from` names.
template <int S, int O>
[[nodiscard]] inline Jet<Wide, S, O> take(const Jet<Wide, S, O>& x, const WideBits from) {
    return part_by_part(x, [&](const Wide part) { return take(part, from); });
}
// Applies a function to two numbers of the same type, part by part. It must be linear.
template <class T, class F>
[[nodiscard]] inline T part_by_part(const T& x, const T& y, const F& f) {
    if constexpr (jet::TraitsOf<T>::jet) {
        T result;
        result.value = f(x.value, y.value);
        jet::each<jet::TraitsOf<T>::spot>(
            [&](const auto i) { result.spot[i] = f(x.spot[i], y.spot[i]); });
        jet::each<jet::TraitsOf<T>::others>(
            [&](const auto i) { result.others[i] = f(x.others[i], y.others[i]); });
        return result;
    } else {
        return f(x, y);
    }
}
template <int O>
[[nodiscard]] inline Jet<Wide, 0, O> with(const Jet<Wide, 0, O>& x, const std::size_t place,
                                          const Jet<float, 0, O>& number) {
    Jet<Wide, 0, O> result;
    result.value = with(x.value, place, number.value);
    jet::each<O>(
        [&](const auto i) { result.others[i] = with(x.others[i], place, number.others[i]); });
    return result;
}

}  // namespace dp::fast
