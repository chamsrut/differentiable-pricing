#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "dividend_dates.hpp"
#include "dp/fast/math.hpp"
#include "numbers.hpp"

// How much the fast pricers for stocks with cash dividends count for an option (task 10C).
//
// The network's pricer counts fully for puts of the promised range, and not at all outside the
// range in which the network was trained. In between, its share falls smoothly from one to zero,
// and the PDE has the rest. So the price does not jump at the edges, and neither do the Greeks.
//
// The shares carry the same derivatives as the numbers of the pricers, because they are a part of
// every Greek.
namespace dp::fast {

template <bool greeks>
using ShareNumber = DatedSpotNumber<greeks, double>;

namespace range {

// The share falls from one to zero between these two. If both are the same, it falls at once.
struct Edge {
    double promised;
    double trained;
};

// Functions of a double, or of a Jet of doubles.
template <class T>
[[nodiscard]] inline auto exp_of(const T& x) {
    const double f = exponential(jet::value(x));
    return jet::chain(x, f, f, f);
}
template <class T>
[[nodiscard]] inline auto log_of(const T& x) {
    const double first = 1.0 / jet::value(x);
    return jet::chain(x, logarithm(jet::value(x)), first, -first * first);
}
template <class T>
[[nodiscard]] inline auto per(const T& x) {
    const double f = 1.0 / jet::value(x);
    return jet::chain(x, f, -f * f, 2.0 * f * f * f);
}
template <class T>
[[nodiscard]] inline auto root_of(const T& x) {
    const double f = square_root(jet::value(x));
    const double first = 0.5 / f;
    return jet::chain(x, f, first, -0.5 * first / jet::value(x));
}
template <class T>
[[nodiscard]] inline auto cdf_of(const T& x) {
    const Normal<double> at = normal(jet::value(x));
    return jet::chain(x, at.cdf, at.pdf, -jet::value(x) * at.pdf);
}

// The share for a number that should be at most `edge.promised`. Its first two derivatives are zero
// at both ends.
template <class T>
[[nodiscard]] inline T at_most(const T& x, const Edge& edge) {
    const double here = jet::value(x);
    if (here <= edge.promised || here >= edge.trained || !(edge.promised < edge.trained)) {
        return as<T>(here <= edge.promised ? 1.0 : 0.0);
    }
    const double scale = 1.0 / (edge.trained - edge.promised);
    const double u = (here - edge.promised) * scale;
    const double left = 1.0 - u;
    return jet::chain(x, 1.0 - u * u * u * (10.0 + u * (6.0 * u - 15.0)),
                      -30.0 * u * u * left * left * scale,
                      -60.0 * u * left * (left - u) * scale * scale);
}
template <class T>
[[nodiscard]] inline T at_least(const T& x, const Edge& edge) {
    return at_most(T(-1.0 * x), {-edge.promised, -edge.trained});
}

}  // namespace range

// --- Puts ----------------------------------------------------------------------------------------

// The range of a network, from the numbers in its file. The spot has no edge here. It is no input
// of the network, and the formula holds for any spot that is large compared with the dividends.
class PutRange {
   public:
    // Both have the numbers of a DividendRange, in the order of apps/dividend_sampling.hpp.
    PutRange(const std::vector<double>& promised, const std::vector<double>& trained) {
        if (promised.size() != numbers || trained.size() != numbers) {
            throw std::invalid_argument("a range has the wrong number of limits");
        }
        const auto edge = [&](const std::size_t index) {
            return range::Edge{promised[index], trained[index]};
        };
        lowest_volatility_ = edge(0);
        highest_volatility_ = edge(1);
        shortest_ = edge(2);
        longest_ = edge(3);
        deviation_ = edge(4);
        lowest_rate_ = edge(5);
        highest_rate_ = edge(6);
        // Index 7 is the lowest borrow cost, which is zero, see checked().
        borrow_cost_ = edge(8);
        most_ = static_cast<std::size_t>(promised[9]);
        smallest_dividend_ = edge(10);
        largest_dividend_ = edge(11);
        all_dividends_ = edge(12);
        zero_spot_ = {promised[13], std::max(trained[13], promised[13] - 0.5)};
        small_ = edge(14);
        large_ = promised[15];
        // Indices 16 and 17 are the spots that the promise is about.
        less_borrow_cost_ = promised[18] != 0.0;
    }

    // Between zero and one. `terms` have to pass checked().
    template <bool greeks>
    [[nodiscard]] ShareNumber<greeks> share(const ExpiryTerms& terms, const double spot,
                                            const double strike, const double volatility) const {
        using T = ShareNumber<greeks>;
        if (surely_promised(terms, spot, strike, volatility)) {
            return as<T>(1.0);
        }
        if (terms.dividends.size() > most_) {
            return {};
        }
        T sigma = as<T>(volatility);
        T rate = as<T>(terms.rate);
        T maturity = as<T>(terms.maturity);
        T log_spot = as<T>(logarithm(spot));
        if constexpr (greeks) {
            log_spot.spot[0] = 1.0;
            rate.others[0] = 1.0;
            sigma.others[1] = 1.0;
            maturity.others[date_input] = -1.0;
        }
        const T deviation = sigma * range::root_of(maturity);
        T share = range::at_least(sigma, lowest_volatility_) *
                  range::at_most(sigma, highest_volatility_) *
                  range::at_least(maturity, shortest_) * range::at_most(maturity, longest_) *
                  range::at_most(deviation, deviation_) * range::at_least(rate, lowest_rate_) *
                  range::at_most(rate, highest_rate_) *
                  range::at_most(T(terms.borrow * range::per(rate)), borrow_cost_);
        if (terms.dividends.empty() || !(jet::value(share) > 0.0)) {
            return share;
        }
        double paid = 0.0;
        for (const dp::CashDividend& dividend : terms.dividends) {
            const T amount = as<T>(dividend.amount / strike);
            share = share * range::at_least(amount, smallest_dividend_) *
                    range::at_most(amount, largest_dividend_);
            paid += dividend.amount;
        }
        const T distance = log_spot - logarithm(paid);
        return share * range::at_most(range::exp_of(T(-1.0 * distance)), all_dividends_) *
               range::at_least(T(distance * range::per(deviation)), zero_spot_) *
               of_interest(terms, strike, rate);
    }

   private:
    static constexpr std::size_t numbers = 19;

    // A quick test. If it fails, the share may still be one.
    [[nodiscard]] bool surely_promised(const ExpiryTerms& terms, const double spot,
                                       const double strike, const double volatility) const {
        const double variance = volatility * volatility * terms.maturity;
        bool inside = volatility >= lowest_volatility_.promised &&
                      volatility <= highest_volatility_.promised &&
                      terms.maturity >= shortest_.promised && terms.maturity <= longest_.promised &&
                      variance <= deviation_.promised * deviation_.promised &&
                      terms.rate >= lowest_rate_.promised && terms.rate <= highest_rate_.promised &&
                      terms.borrow <= borrow_cost_.promised * terms.rate &&
                      terms.dividends.size() <= most_;
        if (terms.dividends.empty() || !inside) {
            return inside;
        }
        // With e^x - 1 between x and x + x^2 for these times.
        const double growth = terms.rate - (less_borrow_cost_ ? terms.borrow : 0.0);
        const double per_strike = 1.0 / strike;
        bool small = true;
        bool large = large_ > 0.0;
        double before = 0.0;
        double paid = 0.0;
        for (const auto [date, price] : terms.dividends) {
            const double amount = price * per_strike;
            const double interest = terms.rate * (date - before);
            inside &= amount >= smallest_dividend_.promised && amount <= largest_dividend_.promised;
            small &= before == 0.0 || amount <= small_.promised * growth * (date - before);
            large &= amount > large_ * (interest + interest * interest);
            before = date;
            paid += price;
        }
        return inside && (small || large) && paid <= all_dividends_.promised * spot &&
               paid <= spot * exponential(-zero_spot_.promised * square_root(variance));
    }

    // Compares every dividend with the interest on the strike since the ex-date before it. Either
    // all but the first are small, or all of them are large.
    template <class T>
    [[nodiscard]] T of_interest(const ExpiryTerms& terms, const double strike,
                                const T& rate) const {
        T small = as<T>(1.0);
        bool large = large_ > 0.0;
        double before = 0.0;
        for (const auto [date, amount] : terms.dividends) {
            const double years = date - before;
            const T interest = range::exp_of(T(years * rate)) - 1.0;
            large = large && amount > large_ * strike * jet::value(interest);
            if (before > 0.0) {
                const double cost =
                    less_borrow_cost_ ? exponential(years * terms.borrow) - 1.0 : 0.0;
                small = small * range::at_most(
                                    T((amount / strike) * range::per(T(interest - cost))), small_);
            }
            before = date;
        }
        return large ? as<T>(1.0) : small;
    }

    range::Edge lowest_volatility_{};
    range::Edge highest_volatility_{};
    range::Edge shortest_{};
    range::Edge longest_{};
    range::Edge deviation_{};
    range::Edge lowest_rate_{};
    range::Edge highest_rate_{};
    range::Edge borrow_cost_{};  // relative to the rate
    std::size_t most_{};
    range::Edge smallest_dividend_{};  // relative to the strike
    range::Edge largest_dividend_{};
    range::Edge all_dividends_{};  // relative to the spot
    range::Edge zero_spot_{};      // -ln(all dividends / spot), in standard deviations
    range::Edge small_{};          // relative to the interest
    double large_{};
    bool less_borrow_cost_{};
};

// --- Calls ---------------------------------------------------------------------------------------

// Between two ex-dates, exercise of a call only pays if the borrow cost of the stock is higher than
// the interest on the strike. Relative to the spot, that is worth at most this much.
//
// Exercise at a time earns the borrow cost from then on, and loses the interest. So it is worth at
// most what a call with the strike K * rate / borrow cost pays on every day, times the borrow cost.
// Today, no such call is worth more than the one that expires last, for a stock that pays nothing.
template <bool greeks>
[[nodiscard]] ShareNumber<greeks> borrow_cost_bound(const ExpiryTerms& terms, const double spot,
                                                    const double strike, const double volatility) {
    using T = ShareNumber<greeks>;
    if (terms.borrow == 0.0) {
        return {};
    }
    T sigma = as<T>(volatility);
    T rate = as<T>(terms.rate);
    T maturity = as<T>(terms.maturity);
    T log_spot = as<T>(logarithm(spot));
    if constexpr (greeks) {
        log_spot.spot[0] = 1.0;
        rate.others[0] = 1.0;
        sigma.others[1] = 1.0;
        maturity.others[date_input] = -1.0;
    }
    const T deviation = sigma * range::root_of(maturity);
    const T interest = rate * maturity;
    const T above_strike =  // the log of the spot, relative to the higher strike
        log_spot - range::log_of(rate) + (logarithm(terms.borrow) - logarithm(strike));
    const T d = (above_strike + interest) * range::per(deviation) - 0.5 * deviation;
    const T call = range::cdf_of(T(d + deviation)) -
                   range::exp_of(T(-1.0 * (above_strike + interest))) * range::cdf_of(d);
    return terms.borrow * maturity * call;
}

// The steps from ex-date to ex-date count fully for a call if they leave out at most the first of
// these, and not at all above the second one.
inline constexpr range::Edge most_left_out{1e-7, 1e-6};

template <bool greeks>
[[nodiscard]] ShareNumber<greeks> share_of_steps(const ExpiryTerms& terms, const double spot,
                                                 const double strike, const double volatility) {
    const auto left_out = borrow_cost_bound<greeks>(terms, spot, strike, volatility);
    if (!(jet::value(left_out) > most_left_out.promised)) {
        return as<ShareNumber<greeks>>(1.0);
    }
    return range::at_most(range::log_of(left_out),
                          {logarithm(most_left_out.promised), logarithm(most_left_out.trained)});
}

}  // namespace dp::fast
