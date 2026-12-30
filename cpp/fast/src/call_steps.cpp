#include "call_steps.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "dp/fast/math.hpp"
#include "dp/fast/simd.hpp"
#include "quick_math.hpp"

namespace dp::fast {
namespace {

// --- Accuracy ------------------------------------------------------------------------------------
//
// With these settings, no price or Greek of 240,000 random calls was off by more than 26% of its
// limit in task 10C.

// On every ex-date, stock prices count up to this many standard deviations away, as seen from
// today. Beyond them, the value is taken to be a line in the stock price.
constexpr double reach = 5.0;
// The largest gap between two points, in standard deviations of the narrower of two normal
// distributions: that of the stock on this date, as seen from the date before, and the one that
// smooths the next kink in the value. The first ex-date needs more points, because gamma divides by
// the variance until then.
constexpr double widest_gap = 1.2;
constexpr double widest_gap_today = 0.7;
constexpr std::size_t least_points = 8;
constexpr std::size_t most_points = 512;
// The search for the lowest price at which exercise pays ends between two prices that are this
// close, in standard deviations of the next period. A cubic finds the place between them.
constexpr double close_enough = 0.1;

constexpr auto places = static_cast<std::size_t>(lanes);

// Points between 0 and 1, for every number of points that is a multiple of eight.
struct Rule {
    AlignedDoubles node;
    AlignedDoubles weight;
};
[[nodiscard]] const Rule& rule_with(const std::size_t points) {
    static const auto rules = [] {
        std::array<Rule, most_points / 8U> all;
        for (std::size_t index = 0; index < all.size(); ++index) {
            const GaussLegendre rule = gauss_legendre(static_cast<int>(8U * (index + 1U)));
            for (std::size_t j = 0; j < rule.nodes.size(); ++j) {
                all[index].node.push_back(0.5 * (1.0 + rule.nodes[j]));
                all[index].weight.push_back(0.5 * rule.weights[j]);
            }
        }
        return all;
    }();
    return rules[points / 8U - 1U];
}

// --- Values --------------------------------------------------------------------------------------

// Everything is in units of the strike, also the stock. Both slopes are in the log of the stock.
struct Worth {
    Vd value{};
    Vd slope{};
    Vd curve{};
    Vd vega{};
    Vd rho{};
};
// Which of these numbers are needed. The others stay zero.
enum class Want { value, slope, greeks };

// A value that is a line in the stock price.
struct Line {
    double constant = 0.0;
    double per_stock = 0.0;
    double vega = 0.0;
    double rho = 0.0;
    [[nodiscard]] bool zero() const { return constant == 0.0 && per_stock == 0.0; }
};
constexpr Line exercise{-1.0, 1.0, 0.0, 0.0};

// The value just before an ex-date, as a function of the log of the stock.
struct ExDate {
    double low;  // the points lie between these two
    double high;
    Line below;
    Line above;
    std::size_t count;
    alignas(64) std::array<double, most_points> place;
    // At each point, times its weight.
    alignas(64) std::array<double, most_points> value;
    alignas(64) std::array<double, most_points> vega;
    alignas(64) std::array<double, most_points> rho;
};

// The time between two dates.
struct Period {
    Period(const double rate, const double borrow, const double volatility_, const double years_)
        : years(years_),
          root(square_root(years_)),
          volatility(volatility_),
          deviation(volatility_ * root),
          per_deviation(1.0 / deviation),
          drift((rate - borrow) * years_ - 0.5 * deviation * deviation),
          of_cash(exponential(-rate * years_)),
          of_stock(exponential(-borrow * years_)) {}

    double years;
    double root;
    double volatility;
    double deviation;
    double per_deviation;
    double drift;     // of the log of the stock
    double of_cash;   // what a unit of cash at the end is worth at the beginning
    double of_stock;  // the same for the stock
};

// --- From the end of a period to its beginning ---------------------------------------------------

// Black-Scholes, for the period before expiry.
[[nodiscard]] Worth before_expiry(const Period& period, const Vd log_stock) {
    const Vd d = (log_stock + period.drift) * period.per_deviation;
    const Normal<Vd> normal = quick_normal(d);
    const Vd stock =
        quick_exponential(log_stock) * period.of_stock * quick_normal(d + period.deviation).cdf;
    const Vd cash = period.of_cash * normal.cdf;
    const Vd density = period.of_cash * normal.pdf;
    return {stock - cash, stock, stock + density * period.per_deviation, density * period.root,
            cash * period.years};
}

// Adds what a line above or below an edge is worth at the beginning of the period. `mean` is that
// of the log of the stock at the end, and `stock` is the forward price, discounted.
template <Want want, bool above>
[[gnu::always_inline]] inline void add_line(Worth& worth, const Line& line, const double edge,
                                            const Period& period, const Vd mean, const Vd stock) {
    const Vd d = (mean - edge) * period.per_deviation;
    const Vd more = d + period.deviation;
    const Normal<Vd> normal = quick_normal(above ? d : Vd(-d));
    const Vd cash = period.of_cash * normal.cdf;
    const Vd from_stock = line.per_stock * stock * quick_normal(above ? more : Vd(-more)).cdf;
    const Vd from_cash = line.constant * cash;
    worth.value += from_stock + from_cash;
    if constexpr (want != Want::value) {
        const double stock_there = line.per_stock * exponential(edge);
        const double value_there = line.constant + stock_there;
        const Vd density = (above ? period.of_cash : -period.of_cash) * normal.pdf;
        worth.slope += from_stock + density * (value_there * period.per_deviation);
        if constexpr (want == Want::greeks) {
            worth.curve +=
                from_stock + density * (period.per_deviation *
                                        (stock_there - value_there * period.per_deviation * d));
            worth.vega += density * (stock_there * period.deviation - value_there * more) /
                              period.volatility +
                          line.vega * cash;
            worth.rho += density * (value_there * period.root / period.volatility) -
                         period.years * from_cash + line.rho * cash;
        }
    }
}

// For a period that ends on an ex-date. The points stay where they are, so the derivatives are
// those of the normal density.
template <Want want>
[[nodiscard]] Worth before(const ExDate& date, const Period& period, const Vd log_stock) {
    const Vd mean = log_stock + period.drift;
    Vd sum{};
    Vd first{};
    Vd second{};
    Vd vega{};
    Vd rho{};
    for (std::size_t j = 0; j < date.count; ++j) {
        const Vd z = (date.place[j] - mean) * period.per_deviation;
        const Vd density = quick_exponential(maximum(z * z * -0.5, constant<Vd>(-100.0)));
        const Vd part = density * date.value[j];
        sum += part;
        if constexpr (want != Want::value) {
            first += part * z;
        }
        if constexpr (want == Want::greeks) {
            second += part * z * z;
            vega += density * date.vega[j];
            rho += density * date.rho[j];
        }
    }
    const double factor = period.of_cash * period.per_deviation * 0.39894228040143267794;
    Worth worth;
    worth.value = factor * sum;
    if constexpr (want != Want::value) {
        const Vd slope = factor * first;  // per standard deviation
        worth.slope = slope * period.per_deviation;
        if constexpr (want == Want::greeks) {
            const Vd curve = factor * second - worth.value;
            worth.curve = curve * (period.per_deviation * period.per_deviation);
            worth.vega = factor * vega + curve / period.volatility - slope * period.root;
            worth.rho = factor * rho + slope * (period.root / period.volatility) -
                        worth.value * period.years;
        }
    }
    const Vd stock = quick_exponential(log_stock) * period.of_stock;
    if (!date.above.zero()) {
        add_line<want, true>(worth, date.above, date.high, period, mean, stock);
    }
    if (!date.below.zero()) {
        add_line<want, false>(worth, date.below, date.low, period, mean, stock);
    }
    return worth;
}

// --- The lowest price at which exercise pays -----------------------------------------------------

struct Exercise {
    bool pays;  // at the highest price that counts
    double log_stock;
};

// `held` gives the value of holding. It is already known at the first prices, from the second one
// on in ascending order. What exercise earns more than holding rises with the stock price.
template <class Held>
[[nodiscard]] Exercise lowest_exercise(const std::array<double, places>& log_stocks,
                                       const Worth& known, const double deviation,
                                       const Held& held) {
    struct Point {
        double log_stock;
        double gain;
        double slope;
    };
    const auto point = [](const double log_stock, const Worth& worth, const std::size_t place) {
        const double stock = exponential(log_stock);
        return Point{log_stock, stock - 1.0 - worth.value[place], stock - worth.slope[place]};
    };
    Point low = point(log_stocks[1], known, 1U);
    Point high = point(log_stocks.back(), known, places - 1U);
    if (high.gain <= 0.0) {
        return {false, 0.0};
    }
    if (low.gain >= 0.0) {
        return {true, low.log_stock};
    }
    const auto narrow = [&](const std::array<double, places>& at, const Worth& worth) {
        for (std::size_t place = 0; place < places; ++place) {
            const Point here = point(at[place], worth, place);
            if (here.log_stock <= low.log_stock) {
                continue;
            }
            if (here.gain > 0.0) {
                high = here;
                return;
            }
            low = here;
        }
    };
    narrow(log_stocks, known);
    while (high.log_stock - low.log_stock > close_enough * deviation) {
        std::array<double, places> between;
        for (std::size_t place = 0; place < places; ++place) {
            between[place] = low.log_stock + (high.log_stock - low.log_stock) *
                                                 static_cast<double>(place + 1U) /
                                                 static_cast<double>(places + 1U);
        }
        narrow(between, held.template operator()<Want::slope>(load(between.data())));
    }
    // The log of the price as a cubic function of the gain. With slopes of at most three times the
    // average one, it rises everywhere.
    const double width = high.log_stock - low.log_stock;
    const double gain = high.gain - low.gain;
    const auto slope = [&](const Point& end) {
        return gain < 3.0 * width * end.slope ? gain / end.slope : 3.0 * width;
    };
    const double t = -low.gain / gain;
    const double left = 1.0 - t;
    return {true, low.log_stock + t * t * (3.0 - 2.0 * t) * width +
                      t * left * (left * slope(low) - t * slope(high))};
}

// --- All dates -----------------------------------------------------------------------------------

template <bool greeks>
class Steps {
   public:
    // `spot` is in units of the strike.
    Steps(const ExpiryTerms& terms, const double spot, const double strike, const double volatility)
        : terms_(terms),
          log_spot_(logarithm(spot)),
          per_strike_(1.0 / strike),
          volatility_(volatility),
          next_kink_(terms.maturity) {}

    // The same number in every place.
    [[nodiscard]] Worth worth() {
        const Vd today = constant<Vd>(log_spot_);
        std::size_t index = terms_.dividends.size();
        Period next = period(index);
        if (index == 0U) {
            return before_expiry(next, today);
        }
        ExDate* later = &dates_[0];
        ExDate* here = &dates_[1];
        {
            --index;
            const Period last = next;
            next = period(index);
            fill(*later, index, next, last,
                 [&]<Want want>(const Vd log_stock) { return before_expiry(last, log_stock); });
        }
        while (index-- > 0U) {
            const Period after = next;
            next = period(index);
            fill(*here, index, next, after, [&]<Want want>(const Vd log_stock) {
                return before<want>(*later, after, log_stock);
            });
            std::swap(here, later);
        }
        return before<all>(*later, next, today);
    }

    // Once worth() has returned.
    [[nodiscard]] const CallChoices& choices() const { return choices_; }

   private:
    static constexpr Want all = greeks ? Want::greeks : Want::value;
    static constexpr Want with_slope = greeks ? Want::greeks : Want::slope;

    // The period that ends with dividend `index`, or with expiry.
    [[nodiscard]] Period period(const std::size_t index) const {
        const double begin = index == 0U ? 0.0 : terms_.dividends[index - 1U].ex_time;
        const double end =
            index == terms_.dividends.size() ? terms_.maturity : terms_.dividends[index].ex_time;
        return {terms_.rate, terms_.borrow, volatility_, end - begin};
    }

    // The value just before dividend `index` is paid, at the end of the period `earlier` and at the
    // beginning of `next`. `after` gives the value once it is paid, for the log of the stock then.
    template <class After>
    void fill(ExDate& date, const std::size_t index, const Period& earlier, const Period& next,
              const After& after) {
        const double time = terms_.dividends[index].ex_time;
        const double dividend = terms_.dividends[index].amount * per_strike_;
        const auto held = [&]<Want want>(const Vd log_stock) {
            const Vd stock = quick_exponential(log_stock);
            // With a volatility far outside the range, rounding may leave nothing.
            const Vd rest = maximum(stock - dividend, constant<Vd>(1e-300));
            Worth worth = after.template operator()<want>(logarithm(rest));
            worth.slope *= stock / rest;
            return worth;
        };

        date.below = date.above = Line{};
        date.count = 0;
        choices_.points[index] = 0;
        // Below `worthless`, the call cannot reach the strike any more.
        const double growth = terms_.rate - terms_.borrow;
        const double left = terms_.maturity - time;
        const double worthless =
            dividend + exponential(-growth * left - reach * volatility_ * square_root(left));
        const auto [lowest, highest] = reachable(index);
        const bool cut = worthless >= lowest;
        if (cut && worthless >= 1.0) {
            // Holding is worth nothing where exercise begins to pay.
            date.low = date.high = 0.0;
            date.above = exercise;
            next_kink_ = time;
            choices_.exercised |= 1U << index;
            return;
        }
        date.low = logarithm(cut ? worthless : lowest);
        date.high = std::max(date.low, highest);
        if (highest <= date.low) {
            return;
        }

        // The value at both ends, and at prices in between to begin the search for exercise. That
        // can only pay above the strike.
        std::array<double, places> log_stocks{date.low};
        const double from = std::max(date.low, 0.0);
        for (std::size_t place = 1; place < places; ++place) {
            const double share = static_cast<double>(place - 1U) / static_cast<double>(places - 2U);
            log_stocks[place] = from + (date.high - from) * share * share;
        }
        const Worth known = held.template operator()<with_slope>(load(log_stocks.data()));
        const auto line_at = [&](const std::size_t place) {
            const double stock = exponential(log_stocks[place]);
            const double per_stock = known.slope[place] / stock;
            return Line{known.value[place] - known.slope[place], per_stock, known.vega[place],
                        known.rho[place]};
        };
        date.above = line_at(places - 1U);
        if (!cut) {
            date.below = line_at(0U);
        }
        double kink = next_kink_;
        const double stock = exponential(date.high);
        const bool may_pay =
            stock * (1.0 - next.of_stock) + dividend * next.of_stock > 1.0 - next.of_cash;
        if (date.high > 0.0 && may_pay) {
            const Exercise found = lowest_exercise(log_stocks, known, next.deviation, held);
            if (found.pays) {
                date.above = exercise;
                date.high = found.log_stock;
                next_kink_ = time;
                choices_.exercised |= 1U << index;
                if (date.high <= date.low) {
                    date.below = exercise;
                    return;
                }
            }
        }

        const double smooth = 1.0 / (volatility_ * volatility_ * (kink - time));
        const double narrower =
            1.0 / square_root(earlier.per_deviation * earlier.per_deviation + smooth);
        const double range = date.high - date.low;
        const double gaps = 0.5 * std::numbers::pi * range /
                            (narrower * (index == 0U ? widest_gap_today : widest_gap));
        date.count = 8U * std::clamp(static_cast<std::size_t>(gaps / 8.0) + 1U, least_points / 8U,
                                     most_points / 8U);
        choices_.points[index] = static_cast<std::uint16_t>(date.count);
        const Rule& rule = rule_with(date.count);
        for (std::size_t j = 0; j < date.count; j += places) {
            const Vd place = date.low + range * load(&rule.node[j]);
            const Vd weight = range * load(&rule.weight[j]);
            const Worth worth = held.template operator()<all>(place);
            store(&date.place[j], place);
            store(&date.value[j], weight * worth.value);
            if constexpr (greeks) {
                store(&date.vega[j], weight * worth.vega);
                store(&date.rho[j], weight * worth.rho);
            }
        }
    }

    // The lowest stock price that counts just before dividend `index`, which can be negative, and
    // the log of the highest one.
    struct Reachable {
        double lowest;
        double highest;
    };
    [[nodiscard]] Reachable reachable(const std::size_t index) const {
        const double growth = terms_.rate - terms_.borrow;
        const double time = terms_.dividends[index].ex_time;
        const double deviation = volatility_ * square_root(time);
        const double center = log_spot_ + growth * time - 0.5 * deviation * deviation;
        double paid = 0.0;
        for (const auto [date, amount] : terms_.dividends.first(index)) {
            paid += amount * per_strike_ * exponential(growth * (time - date));
        }
        // The value of the stock itself spreads around a mean that is higher by the variance.
        return {exponential(center - reach * deviation) - paid,
                center + (reach + deviation) * deviation};
    }

    const ExpiryTerms& terms_;
    double log_spot_;
    double per_strike_;
    double volatility_;
    double next_kink_;  // the next date at which exercise may pay, or expiry
    std::array<ExDate, 2> dates_;
    CallChoices choices_{};
};

}  // namespace

template <bool greeks>
Quote<greeks> stepped_call(const ExpiryTerms& terms, const double spot, const double strike,
                           const double volatility) {
    const Worth worth = Steps<greeks>(checked(terms), spot / strike, strike, volatility).worth();
    const double value = worth.value[0];
    if constexpr (greeks) {
        const double slope = worth.slope[0];
        const double curve = worth.curve[0] - slope;  // gamma times the square of the spot
        const double theta = terms.rate * value - (terms.rate - terms.borrow) * slope -
                             0.5 * volatility * volatility * curve;
        return {strike * value,         strike * slope / spot, strike * curve / (spot * spot),
                strike * worth.vega[0], strike * theta,        strike * worth.rho[0]};
    } else {
        return strike * value;
    }
}
CallChoices call_choices(const ExpiryTerms& terms, const double spot, const double strike,
                         const double volatility) {
    Steps<false> steps(checked(terms), spot / strike, strike, volatility);
    static_cast<void>(steps.worth());
    return steps.choices();
}
template Quote<false> stepped_call<false>(const ExpiryTerms&, double, double, double);
template Quote<true> stepped_call<true>(const ExpiryTerms&, double, double, double);

}  // namespace dp::fast
