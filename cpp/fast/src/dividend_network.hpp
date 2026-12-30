#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include "dividend_curves.hpp"
#include "dividend_formula.hpp"
#include "dividend_single.hpp"

// The small network that corrects the start curves of dividend_curves.hpp.
//
// One half works on the time between the last ex-date and expiry. From four numbers it finds the
// ten terms of one correction for that time. The other half works on each period before an ex-date
// by itself. It sees the same four numbers, ten more of its own period, and some of the next two.
// It finds the five terms of the period's correction. Both have one hidden layer, whose units are
// sqrt(1 + x^2). In the second half, the numbers of the period also go to the output directly.
namespace dp::fast {

// --- What the network sees -----------------------------------------------------------------------

struct NetworkInputs {
    static constexpr std::size_t whole = 4;       // of the option
    static constexpr std::size_t own = 10;        // of the period
    static constexpr std::size_t next = 5;        // the first ones of the next period
    static constexpr std::size_t after_next = 3;  // and of the one after that
    static constexpr std::size_t period = own + next + after_next;
};

// The numbers of the option. `root` is the square root of the time between the last ex-date and
// expiry.
template <bool greeks>
[[nodiscard, gnu::always_inline]] inline std::array<Number<greeks, Wide>, NetworkInputs::whole>
numbers_of_option(const Option<greeks>& option, const float root) {
    using Vector = Number<greeks, Wide>;
    const Vector per_volatility = option.volatility.over(Wide{} + root);
    return {Vector(option.rate * per_volatility), Vector(option.borrow * per_volatility),
            option.volatility.times(Wide{} + root), as<Vector>(root)};
}

// The numbers of the period in each place. `rest` is the time from the ex-date to expiry, and
// `later_slope` is how fast the log of the start curve rises where the next period begins, per
// year.
template <bool greeks, class Time>
[[nodiscard, gnu::always_inline]] inline std::array<Number<greeks, Wide>, NetworkInputs::own>
numbers_of_period(const Option<greeks>& option, const PeriodCurve<greeks>& period, const Time& rest,
                  const Number<greeks, Wide>& later_slope) {
    using Vector = Number<greeks, Wide>;
    using Rated = RateNumber<greeks, Wide>;
    const Vector per_volatility = option.volatility.over(period.root_of_wait);
    // The slope can be very large, so it is squeezed into (-1, 1).
    const Vector steep = later_slope * per_volatility;
    return {as<Vector>(reciprocal(period.share)),
            Vector(period.amount * reciprocal(Vector(period.after * period.unit))),
            as<Vector>(period.root_of_wait * reciprocal_root(Rated(period.wait + rest))),
            period.unit,
            Vector(option.rate * per_volatility),
            Vector(option.growth * per_volatility - 0.5F * period.unit),
            period.beginning.width,
            Vector((option.borrow * reciprocal(option.rate)) * period.after),
            Vector(steep * reciprocal_root(Vector(steep * steep + 1.0F))),
            period.late_sums};
}

// How the numbers of the first period change per year from day to day. Only those change that
// depend on its length.
template <bool greeks>
[[nodiscard]] inline std::array<float, NetworkInputs::own> first_numbers_by_date(
    const SinglePut<greeks>& put) {
    const LaterBeginning& later = put.later_beginning();
    const float share = jet::value(put.curves().share)[0];
    std::array<float, NetworkInputs::own> result{};
    result[0] = -later.share[0] / (share * share);
    result[6] = later.width[0];
    result[9] = later.late_sums[0];
    return result;
}

// --- The correction before expiry ----------------------------------------------------------------

// The boundary without dividends gets a correction of volatility * sqrt(t) * c(x), where t is the
// time that is left, and x the square root of t as a share of the time between the last ex-date and
// expiry. c is a sum of Chebyshev polynomials of 2 x - 1.
inline constexpr std::size_t late_correction_terms = 10;

// The polynomials at `last_points`, times x: how much every term changes the gaps there, in units
// of the square root of that share. And how this changes from day to day. The boundary stays where
// it is, but the points move towards expiry.
struct LateTerms {
    std::array<std::array<double, wide>, late_correction_terms> gaps{};
    std::array<std::array<double, wide>, late_correction_terms> by_date{};
    LateTerms() {
        for (std::size_t at = 0; at < wide; ++at) {
            const auto x = static_cast<double>(last_points.root[at]);
            const double y = 2.0 * x - 1.0;
            std::array<double, late_correction_terms> term{1.0, y};
            std::array<double, late_correction_terms> slope{0.0, 2.0};
            for (std::size_t k = 2; k < late_correction_terms; ++k) {
                term[k] = 2.0 * y * term[k - 1U] - term[k - 2U];
                slope[k] = 4.0 * term[k - 1U] + 2.0 * y * slope[k - 1U] - slope[k - 2U];
            }
            for (std::size_t k = 0; k < late_correction_terms; ++k) {
                gaps[k][at] = x * term[k];
                by_date[k][at] = -0.5 * x * (term[k] + x * slope[k]);
            }
        }
    }
};

// --- The weights ---------------------------------------------------------------------------------

template <std::size_t Width>
struct DividendWeights {
    static_assert(Width % wide == 0U);
    // The outputs of a period come in one vector: its terms, and then their sum.
    static constexpr std::size_t outputs = correction_terms + 1U;
    static constexpr std::size_t hidden_inputs = NetworkInputs::whole + NetworkInputs::period;
    static constexpr std::size_t count =
        (NetworkInputs::whole + 1U) * Width + (Width + 1U) * late_correction_terms +
        (hidden_inputs + 1U) * Width + (NetworkInputs::period + 1U) * correction_terms +
        Width * correction_terms;

    // The time between the last ex-date and expiry.
    alignas(64) std::array<std::array<float, Width>, NetworkInputs::whole> late_hidden{};
    alignas(64) std::array<float, Width> late_hidden_start{};
    // [unit][point], see LateTerms.
    alignas(64) std::array<std::array<float, wide>, Width> gaps{};
    alignas(64) std::array<float, wide> gaps_start{};
    alignas(64) std::array<std::array<float, wide>, Width> gaps_by_date{};
    alignas(64) std::array<float, wide> gaps_by_date_start{};
    // One period. Behind the hidden units are the outputs, which its own numbers reach directly.
    alignas(64) std::array<std::array<float, Width>, NetworkInputs::whole> hidden_by_option{};
    alignas(64) std::array<std::array<float, Width + wide>, NetworkInputs::period> hidden{};
    alignas(64) std::array<float, Width + wide> hidden_start{};
    alignas(64) std::array<std::array<float, Width>, outputs> out{};  // [output][unit]

    // Takes the weights in the order of a model file, layer by layer. A layer has one row of
    // weights for each output, and then one constant for each output. The layers are: the hidden
    // one and the last one for the time before expiry; the hidden one for a period, which sees the
    // numbers of the option first; the direct way from the numbers of the period to its terms; and
    // the way from the hidden units to the terms, without constants.
    explicit DividendWeights(std::span<const double> file) {
        const auto is_number = [](const double x) { return std::isfinite(static_cast<float>(x)); };
        if (file.size() != count || !std::all_of(file.begin(), file.end(), is_number)) {
            throw std::invalid_argument("not the weights of this network");
        }
        const auto take_layer = [&](const std::size_t from, const std::size_t to,
                                    const auto& weight, const auto& constant) {
            for (std::size_t output = 0; output < to; ++output) {
                for (std::size_t input = 0; input < from; ++input) {
                    weight(input, output, file[output * from + input]);
                }
            }
            file = file.subspan(from * to);
            if constexpr (!std::is_same_v<decltype(constant), const std::nullptr_t&>) {
                for (std::size_t output = 0; output < to; ++output) {
                    constant(output, file[output]);
                }
                file = file.subspan(to);
            }
        };
        const auto into = [](auto& layer) {
            return [&layer](const std::size_t input, const std::size_t output, const double x) {
                layer[input][output] = static_cast<float>(x);
            };
        };
        const auto constants_into = [](auto& start) {
            return [&start](const std::size_t output, const double x) {
                start[output] = static_cast<float>(x);
            };
        };
        // The last output is the sum of the terms.
        const auto add_to = [](float& number, float& sum_, const double x) {
            number = static_cast<float>(x);
            sum_ += number;
        };
        take_layer(NetworkInputs::whole, Width, into(late_hidden),
                   constants_into(late_hidden_start));
        // The terms are added up at the points right away.
        const LateTerms late;
        const auto add_term = [&](const std::size_t term, const double x, auto& at, auto& by_date) {
            for (std::size_t point = 0; point < wide; ++point) {
                at[point] += static_cast<float>(x * late.gaps[term][point]);
                by_date[point] += static_cast<float>(x * late.by_date[term][point]);
            }
        };
        take_layer(
            Width, late_correction_terms,
            [&](const std::size_t unit, const std::size_t term, const double x) {
                add_term(term, x, gaps[unit], gaps_by_date[unit]);
            },
            [&](const std::size_t term, const double x) {
                add_term(term, x, gaps_start, gaps_by_date_start);
            });
        take_layer(
            hidden_inputs, Width,
            [&](const std::size_t input, const std::size_t output, const double x) {
                (input < NetworkInputs::whole ? hidden_by_option[input][output]
                                              : hidden[input - NetworkInputs::whole][output]) =
                    static_cast<float>(x);
            },
            constants_into(hidden_start));
        take_layer(
            NetworkInputs::period, correction_terms,
            [&](const std::size_t input, const std::size_t term, const double x) {
                add_to(hidden[input][Width + term], hidden[input][Width + correction_terms], x);
            },
            [&](const std::size_t term, const double x) {
                add_to(hidden_start[Width + term], hidden_start[Width + correction_terms], x);
            });
        take_layer(
            Width, correction_terms,
            [&](const std::size_t unit, const std::size_t term, const double x) {
                add_to(out[term][unit], out[correction_terms][unit], x);
            },
            nullptr);
    }
};

// --- Sums of products ----------------------------------------------------------------------------

// Rows of a matrix in the first index: the numbers themselves, and then their derivatives.
template <std::size_t Rows, std::size_t Vectors>
using Sums = std::array<std::array<Wide, Vectors>, Rows>;

// Adds every input times its weights, for several rows at once. `number(input, row)` is one input.
// A processor works on several sums at once, so each is split into `Split` parts. The compiler
// keeps them in registers only if they are variables of a function of their own.
template <std::size_t Inputs, std::size_t Split, std::size_t Rows, std::size_t Vectors,
          std::size_t Stride, class NumberAt>
[[gnu::noinline]] void add_inputs(Sums<Rows, Vectors>& sums,
                                  const std::array<std::array<float, Stride>, Inputs>& weights,
                                  const NumberAt& number) {
    static_assert(Inputs % Split == 0U && Vectors * wide <= Stride);
    std::array<Wide, Rows * Vectors * Split> own;
    jet::each<static_cast<int>(own.size())>([&](const auto k) {
        own[k] = k % Split == 0U ? sums[k / Split / Vectors][k / Split % Vectors] : Wide{};
    });
#pragma GCC unroll 1
    for (std::size_t input = 0; input < Inputs; input += Split) {
        jet::each<static_cast<int>(Split)>([&](const auto s) {
            const float* const w = weights[input + s].data();
            jet::each<static_cast<int>(Rows)>([&](const auto row) {
                const Wide x = Wide{} + number(input + s, row);
                jet::each<static_cast<int>(Vectors)>([&](const auto v) {
                    own[(row * Vectors + v) * Split + s] += x * load_vector<Wide>(w + v * wide);
                });
            });
        });
    }
    jet::each<static_cast<int>(Rows * Vectors)>([&](const auto k) {
        Wide sum_ = own[k * Split];
        jet::each<static_cast<int>(Split) - 1>(
            [&](const auto s) { sum_ += own[k * Split + s + 1U]; });
        sums[k / Vectors][k % Vectors] = sum_;
    });
}

// The hidden units: sqrt(1 + x^2) of each sum. The rows behind the first one are derivatives.
template <std::size_t Rows, std::size_t Vectors, std::size_t SumVectors>
[[gnu::always_inline]] inline void activate(const Sums<Rows, SumVectors>& sums,
                                            Sums<Rows, Vectors>& units) {
    jet::each<static_cast<int>(Vectors)>([&](const auto v) {
        const Wide x = sums[0][v];
        const Wide square = x * x + 1.0F;
        const Wide per_root = reciprocal_root(square);
        units[0][v] = square * per_root;
        const Wide steepness = x * per_root;
        jet::each<static_cast<int>(Rows) - 1>(
            [&](const auto row) { units[row + 1U][v] = sums[row + 1U][v] * steepness; });
    });
}

// --- One option ----------------------------------------------------------------------------------

// The value of a number (row 0), or one of its derivatives.
template <std::size_t Row, class V>
[[nodiscard, gnu::always_inline]] inline auto& row_of(V& x) {
    if constexpr (!jet::TraitsOf<std::remove_const_t<V>>::jet) {
        return x;
    } else if constexpr (Row == 0U) {
        return x.value;
    } else {
        return x.others[Row - 1U];
    }
}

// How the terms of the first period and their sum change per year, because its numbers do. `sums`
// are those of its hidden layer.
template <std::size_t Width>
[[nodiscard, gnu::noinline]] Wide first_terms_by_date(
    const DividendWeights<Width>& weights, const std::array<float, NetworkInputs::own>& numbers,
    const std::array<Wide, Width / wide + 1U>& sums) {
    constexpr std::size_t vectors = Width / wide;
    std::array<Wide, vectors + 1U> moved{};
    for (std::size_t input = 0; input < numbers.size(); ++input) {
        for (std::size_t v = 0; v <= vectors; ++v) {
            moved[v] += numbers[input] * load_vector<Wide>(&weights.hidden[input][v * wide]);
        }
    }
    std::array<Wide, 8> products{};
    for (std::size_t v = 0; v < vectors; ++v) {
        const Wide unit = moved[v] * sums[v] * reciprocal_root(Wide(sums[v] * sums[v] + 1.0F));
        for (std::size_t k = 0; k < DividendWeights<Width>::outputs; ++k) {
            products[k] += unit * load_vector<Wide>(&weights.out[k][v * wide]);
        }
    }
    return moved[vectors] + only(all_places < 8, sums_of_eight(products));
}

// The corrections for one option after its `start()`.
template <bool greeks, std::size_t Width>
[[nodiscard, gnu::flatten]] SingleCorrections<greeks> corrections(
    const DividendWeights<Width>& weights, const SinglePut<greeks>& put) {
    using Vector = Number<greeks, Wide>;
    constexpr std::size_t rows = greeks ? 1U + greek_inputs : 1U;
    constexpr std::size_t vectors = Width / wide;
    SingleCorrections<greeks> result;
    const DividendDates<greeks>& dates = put.dates();
    const Option<greeks>& option = put.option();
    const float root = std::sqrt(dates.life);
    const auto of_option = numbers_of_option(option, root);
    // What the numbers of the option add to a hidden layer.
    const auto add_option = [&](auto& sums, const auto& layer) {
        jet::each<static_cast<int>(rows)>([&](const auto row) {
            jet::each<static_cast<int>(vectors)>([&](const auto v) {
                jet::each<static_cast<int>(NetworkInputs::whole)>([&](const auto input) {
                    sums[row][v] += row_of<row>(of_option[input]) *
                                    load_vector<Wide>(layer[input].data() + v * wide);
                });
            });
        });
    };
    const auto start_with = [](auto& sums, const auto& constants) {
        jet::each<static_cast<int>(
            rows * std::tuple_size_v<std::remove_cvref_t<decltype(sums[0])>>)>([&](const auto k) {
            constexpr std::size_t size = std::tuple_size_v<std::remove_cvref_t<decltype(sums[0])>>;
            sums[k / size][k % size] =
                k < size ? load_vector<Wide>(constants.data() + k * wide) : Wide{};
        });
    };

    // The time between the last ex-date and expiry.
    {
        Sums<rows, vectors> sums;
        start_with(sums, weights.late_hidden_start);
        add_option(sums, weights.late_hidden);
        alignas(64) std::array<std::array<float, Width>, rows> units;
        {
            Sums<rows, vectors> active;
            activate(sums, active);
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t v = 0; v < vectors; ++v) {
                    store_vector<Wide>(&units[row][v * wide], active[row][v]);
                }
            }
        }
        reload(units);
        Sums<rows, 1> out;
        start_with(out, weights.gaps_start);
        add_inputs<Width, 8>(out, weights.gaps, [&](const std::size_t unit, const std::size_t row) {
            return units[row][unit];
        });
        jet::each<static_cast<int>(rows)>([&](const auto row) {
            row_of<row>(result.gaps) = row_of<row>(put.start_gaps()) + root * out[row][0];
        });
        if constexpr (greeks) {
            if (dates.count == 0U) {
                Sums<1, 1> change;
                change[0][0] = load_vector<Wide>(weights.gaps_by_date_start.data());
                add_inputs<Width, 8>(
                    change, weights.gaps_by_date,
                    [&](const std::size_t unit, std::size_t) { return units[0][unit]; });
                result.gaps_by_date = put.start_gaps_by_date() + (1.0F / root) * change[0][0];
                // From day to day, all numbers of the option fall like the root.
                for (std::size_t v = 0; v < vectors; ++v) {
                    const Wide x = sums[0][v];
                    const Wide by_root =
                        x - load_vector<Wide>(weights.late_hidden_start.data() + v * wide);
                    store_vector<Wide>(&units[1][v * wide],
                                       (by_root * x) * reciprocal_root(Wide(x * x + 1.0F)));
                }
                reload(units);
                Sums<1, 1> moved{};
                add_inputs<Width, 8>(moved, weights.gaps, [&](const std::size_t unit, std::size_t) {
                    return units[1][unit];
                });
                result.moved_gaps =
                    (-1.0F / root) * (0.5F * (moved[0][0] + out[0][0]) + change[0][0]);
            }
        }
    }
    if (put.first() == dates.count) {
        return result;
    }

    // What the network sees of each period. Behind the last one, all numbers are zero.
    alignas(64) std::array<Row<Vector>, NetworkInputs::own> numbers;
    {
        const WideBits used = all_places < static_cast<std::int32_t>(dates.count);
        const auto own = numbers_of_period(option, put.curves(), Wide(dates.maturity - dates.to),
                                           put.later_slopes());
        jet::each<static_cast<int>(NetworkInputs::own)>([&](const auto k) {
            numbers[k].set(part_by_part(own[k], [&](const Wide x) { return only(used, x); }));
        });
    }
    reload(numbers);
    Sums<rows, vectors + 1U> common;
    start_with(common, weights.hidden_start);
    add_option(common, weights.hidden_by_option);
#pragma GCC unroll 1
    for (std::size_t i = put.first(); i < dates.count; ++i) {
        Sums<rows, vectors + 1U> sums = common;
        add_inputs<NetworkInputs::period, greeks ? 1 : 3>(
            sums, weights.hidden, [&](const std::size_t input, const std::size_t row) {
                constexpr std::size_t own = NetworkInputs::own;
                constexpr std::size_t next = NetworkInputs::next;
                const std::size_t later = input < own ? 0U : input < own + next ? 1U : 2U;
                const std::size_t which =
                    input - (later > 0U ? own : 0U) - (later > 1U ? next : 0U);
                return numbers[which].part(row)[i + later];
            });
        Sums<rows, vectors> units;
        activate(sums, units);
        jet::each<static_cast<int>(rows)>([&](const auto row) {
            std::array<Wide, 8> products;
            jet::each<8>([&](const auto k) {
                products[k] = Wide{};
                if constexpr (k < DividendWeights<Width>::outputs) {
                    jet::each<static_cast<int>(vectors)>([&](const auto v) {
                        products[k] += units[row][v] * load_vector<Wide>(&weights.out[k][v * wide]);
                    });
                }
            });
            row_of<row>(result.terms[i]) =
                sums[row][vectors] + only(all_places < 8, sums_of_eight(products));
        });
        if constexpr (greeks) {
            if (i == 0U) {
                result.first_terms_by_date =
                    first_terms_by_date(weights, first_numbers_by_date(put), sums[0]);
            }
        }
    }
    return result;
}

}  // namespace dp::fast
