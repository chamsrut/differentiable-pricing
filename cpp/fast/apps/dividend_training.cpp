// What Python needs from the pricer for cash dividends to train a network, as a shared library
// (task 10C). python/src/differentiable_pricing/ml/american_dividend_pricer.py calls it.
//
// Problems are rows of doubles, see problem_rows.hpp. The network finds 80 terms for each problem:
// ten for the time before expiry, and then five for each of 14 periods. SingleCorrections in
// dividend_single.hpp says what they do. Every function returns nullptr, or what went wrong. That
// text stays valid until the next call on the same thread.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include "../src/dividend_network.hpp"
#include "../src/dividend_single.hpp"
#include "dp/fast/math.hpp"
#include "problem_rows.hpp"

namespace {

using dp::fast::correction_terms;
using dp::fast::DividendProblem;
using dp::fast::late_correction_terms;
using dp::fast::LateTerms;
using dp::fast::most_dividends;
using dp::fast::NetworkInputs;
using dp::fast::SingleCorrections;
using dp::fast::SinglePut;
using dp::fast::Wide;
using dp::fast::wide;

constexpr std::size_t inputs = NetworkInputs::whole + most_dividends * NetworkInputs::period;
constexpr std::size_t terms = late_correction_terms + most_dividends * correction_terms;
// A number and its derivatives for the rate and the volatility. The last row of the network's
// numbers says how they change per year from day to day.
template <bool greeks>
constexpr std::size_t parts = greeks ? 1U + dp::fast::greek_inputs : 1U;
template <bool greeks>
constexpr std::size_t rows_of = greeks ? parts<greeks> + 1U : 1U;

[[nodiscard]] dp::fast::ExpiryTerms terms_of(const DividendProblem& problem) {
    return {problem.rate, problem.yield, problem.maturity, problem.dividends};
}

// Calls `action(row, problem)` for every problem.
template <class Action>
[[nodiscard]] const char* for_each_problem(const std::size_t rows, const double* const problems,
                                           const Action& action) {
    thread_local std::string message;
    const dp::fast::FlushDenormals flush;
    std::size_t row = 0;
    try {
        for (; row < rows; ++row) {
            action(row, problem_of({problems + row * problem_numbers, problem_numbers}));
        }
    } catch (const std::exception& error) {
        message = "problem " + std::to_string(row) + ": " + error.what();
        return message.c_str();
    }
    return nullptr;
}

// --- What the network sees -----------------------------------------------------------------------

template <bool greeks>
void find_inputs(const DividendProblem& problem, double* const result, std::int32_t* const used) {
    SinglePut<greeks> put(terms_of(problem), 1.0, 1.0, problem.volatility);
    put.start();
    const auto& dates = put.dates();
    used[0] = static_cast<std::int32_t>(put.first());
    used[1] = static_cast<std::int32_t>(dates.count);
    std::fill_n(result, rows_of<greeks> * inputs, 0.0);
    const auto of_option = numbers_of_option(put.option(), std::sqrt(dates.life));
    const auto of_periods = numbers_of_period(put.option(), put.curves(),
                                              Wide(dates.maturity - dates.to), put.later_slopes());
    dp::fast::jet::each<static_cast<int>(parts<greeks>)>([&](const auto part) {
        double* out = result + part * inputs;
        for (const auto& number : of_option) {
            *out++ = static_cast<double>(dp::fast::row_of<part>(number)[0]);
        }
        const auto add = [&](const std::size_t count, const std::size_t period) {
            for (std::size_t k = 0; k < count; ++k, ++out) {
                if (period < dates.count) {
                    *out = static_cast<double>(dp::fast::row_of<part>(of_periods[k])[period]);
                }
            }
        };
        for (std::size_t period = put.first(); period < dates.count; ++period) {
            out = result + part * inputs + NetworkInputs::whole + period * NetworkInputs::period;
            add(NetworkInputs::own, period);
            add(NetworkInputs::next, period + 1U);
            add(NetworkInputs::after_next, period + 2U);
        }
    });
    if constexpr (greeks) {
        double* const by_date = result + parts<greeks> * inputs;
        if (dates.count == 0U) {
            // All numbers of the option are multiples of the root of the time to expiry.
            for (std::size_t k = 0; k < NetworkInputs::whole; ++k) {
                by_date[k] = -0.5 * result[k] / static_cast<double>(dates.life);
            }
        } else if (put.first() == 0U) {
            std::ranges::copy(first_numbers_by_date(put), by_date + NetworkInputs::whole);
        }
    }
}

// --- Prices from the terms -----------------------------------------------------------------------

// The terms of one problem in the form that the pricer takes. With Greeks, `found` also has their
// derivatives for the rate and then for the volatility, and how they change per year from day to
// day, unless `constant` says that all of that is zero.
template <bool greeks>
[[nodiscard]] SingleCorrections<greeks> corrections_from(const double* const found,
                                                         const SinglePut<greeks>& put,
                                                         const bool constant) {
    static const LateTerms late;
    SingleCorrections<greeks> result{};
    const auto& dates = put.dates();
    const float root = std::sqrt(dates.life);
    const auto sum_at = [&](const auto& polynomials, const double* const x) {
        Wide sums;
        for (std::size_t point = 0; point < wide; ++point) {
            double sum = 0.0;
            for (std::size_t k = 0; k < late_correction_terms; ++k) {
                sum += x[k] * polynomials[k][point];
            }
            sums[point] = static_cast<float>(sum);
        }
        return sums;
    };
    result.gaps = put.start_gaps();
    dp::fast::jet::each<static_cast<int>(parts<greeks>)>([&](const auto part) {
        if (part > 0 && constant) {
            return;
        }
        const double* const own = found + part * terms;
        dp::fast::row_of<part>(result.gaps) += root * sum_at(late.gaps, own);
        for (std::size_t period = put.first(); period < dates.count; ++period) {
            Wide& numbers = dp::fast::row_of<part>(result.terms[period]);
            float sum = 0.0F;
            for (std::size_t k = 0; k < correction_terms; ++k) {
                numbers[k] =
                    static_cast<float>(own[late_correction_terms + period * correction_terms + k]);
                sum += numbers[k];
            }
            numbers[correction_terms] = sum;
        }
    });
    if constexpr (greeks) {
        const double* const by_date = constant ? nullptr : found + parts<greeks> * terms;
        if (dates.count == 0U) {
            const Wide along = sum_at(late.by_date, found);
            result.gaps_by_date = put.start_gaps_by_date() + (1.0F / root) * along;
            result.moved_gaps = (-1.0F / root) * (0.5F * sum_at(late.gaps, found) + along);
            if (by_date != nullptr) {
                result.moved_gaps += root * sum_at(late.gaps, by_date);
            }
        } else if (by_date != nullptr) {
            float sum = 0.0F;
            for (std::size_t k = 0; k < correction_terms; ++k) {
                result.first_terms_by_date[k] =
                    static_cast<float>(by_date[late_correction_terms + k]);
                sum += result.first_terms_by_date[k];
            }
            result.first_terms_by_date[correction_terms] = sum;
        }
    }
    return result;
}

struct PriceAndDelta {
    double price;
    double delta;
    // Whether the put would be exercised. If it has to wait, that is where the spot is below
    // today's boundary.
    bool exercised;
};

// One problem at one spot, for any terms.
class Trial {
   public:
    // `training` leaves out the correction of dividend_waiting.hpp.
    Trial(const DividendProblem& problem, const double spot, const bool training)
        : put_(terms_of(problem), spot, 1.0, problem.volatility) {
        put_.start();
        if (training) {
            put_.leave_out_closed_form();
        }
    }
    // If the put `waits`, nobody may exercise it right now.
    [[nodiscard]] PriceAndDelta operator()(const std::array<double, terms>& found,
                                           const bool waits) {
        put_.finish(corrections_from<true>(found.data(), put_, true));
        const dp::fast::AllGreeks all = waits ? put_.quote_of_waiting() : put_.quote();
        return {all.price, all.delta, waits ? put_.exercised() : all.delta == -1.0};
    }
    // Calls `action` for the place of each term that this problem uses.
    template <class Action>
    void each_term(const Action& action) const {
        for (std::size_t k = 0; k < late_correction_terms; ++k) {
            action(k);
        }
        for (std::size_t k = put_.first() * correction_terms;
             k < put_.dates().count * correction_terms; ++k) {
            action(late_correction_terms + k);
        }
    }

   private:
    SinglePut<true> put_;
};

void write_all(const dp::fast::AllGreeks& quote, double* const results, const std::size_t row) {
    const auto [price, delta, gamma, vega, theta, rho] = quote;
    const std::array<double, 6> all{price, delta, gamma, vega, theta, rho};
    std::copy(all.begin(), all.end(), results + row * all.size());
}

}  // namespace

extern "C" {

// What the network sees of each problem: 4 numbers of the option, and then 18 for each of its 14
// periods, or zeros. With `slopes`, there follow their derivatives for the rate, then those for the
// volatility, and then how they change per year from day to day. `used` gets two numbers for each
// problem: the first period with terms, and the number of dividends.
const char* dp_dividend_inputs(const std::size_t rows, const double* const problems,
                               const std::int32_t slopes, double* const result,
                               std::int32_t* const used) {
    return for_each_problem(rows, problems, [&](const std::size_t row, const auto& problem) {
        slopes != 0
            ? find_inputs<true>(problem, result + row * rows_of<true> * inputs, used + 2U * row)
            : find_inputs<false>(problem, result + row * inputs, used + 2U * row);
    });
}

// Prices and deltas: for each problem first the prices at all its spots, and then the deltas. If
// `waiting` is not null, they are for training. Then it says for each of them whether nobody may
// exercise the put right now, and none gets the correction of dividend_waiting.hpp. If `step` is
// positive, `reactions` gets how each of these numbers changes with each term: its change when the
// term rises by `step`, per unit. Where the spot and today's boundary would change sides, there is
// a kink, so the term falls instead. All reactions of a put that is exercised are zero.
const char* dp_dividend_prices(const std::size_t rows, const std::size_t spots,
                               const double* const problems, const double* const spot,
                               const std::uint8_t* const waiting, const double* const found,
                               const double step, double* const results, float* const reactions) {
    return for_each_problem(rows, problems, [&](const std::size_t row, const auto& problem) {
        std::array<double, terms> moved;
        std::copy_n(found + row * terms, terms, moved.begin());
        double* const prices = results + row * 2U * spots;
        float* const by_price = step > 0.0 ? reactions + row * 2U * spots * terms : nullptr;
        if (by_price != nullptr) {
            std::fill_n(by_price, 2U * spots * terms, 0.0F);
        }
        for (std::size_t place = 0; place < spots; ++place) {
            Trial trial(problem, spot[row * spots + place], waiting != nullptr);
            const bool waits = waiting != nullptr && waiting[row * spots + place] != 0;
            const PriceAndDelta here = trial(moved, waits);
            prices[place] = here.price;
            prices[spots + place] = here.delta;
            if (by_price == nullptr || (!waits && here.exercised)) {
                continue;
            }
            trial.each_term([&](const std::size_t term) {
                const double own = moved[term];
                for (const double move : {step, -step}) {
                    moved[term] = own + move;
                    const PriceAndDelta there = trial(moved, waits);
                    if (there.exercised == here.exercised) {
                        by_price[place * terms + term] =
                            static_cast<float>((there.price - here.price) / move);
                        by_price[(spots + place) * terms + term] =
                            static_cast<float>((there.delta - here.delta) / move);
                        break;
                    }
                }
                moved[term] = own;
            });
        }
    });
}

// The price and all Greeks of a European put for each problem, in the order of AllGreeks.
const char* dp_dividend_europeans(const std::size_t rows, const double* const problems,
                                  const double* const spot, double* const results) {
    return for_each_problem(rows, problems, [&](const std::size_t row, const auto& problem) {
        const dp::fast::ExpiryTerms expiry = terms_of(problem);
        const SinglePut<true> put(expiry, spot[row], 1.0, problem.volatility);
        write_all(dp::fast::quote_of(expiry, spot[row], problem.volatility, put.european()),
                  results, row);
    });
}

// The same for American puts, with the terms of a network. Here the terms come with their
// derivatives: 80 terms, 80 derivatives for the rate, 80 for the volatility, and how the 80 terms
// change per year from day to day.
const char* dp_dividend_quotes(const std::size_t rows, const double* const problems,
                               const double* const spot, const double* const found,
                               double* const results) {
    return for_each_problem(rows, problems, [&](const std::size_t row, const auto& problem) {
        SinglePut<true> put(terms_of(problem), spot[row], 1.0, problem.volatility);
        put.start();
        put.finish(corrections_from<true>(found + row * rows_of<true> * terms, put, false));
        write_all(put.quote(), results, row);
    });
}

}  // extern "C"
