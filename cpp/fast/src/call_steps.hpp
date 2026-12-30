#pragma once

#include <array>
#include <cstdint>

#include "dividend_dates.hpp"
#include "dividend_quote.hpp"

// American calls on a stock with cash dividends (task 10C). They need no network.
//
// Early exercise of a call pays just before an ex-date, or not at all. The only other reason would
// be a borrow cost that is higher than the interest on the strike, for a stock far above it. That
// is left out here, and borrow_cost_bound() in dividend_range.hpp says how much it may be worth.
//
// So the pricer steps back from one ex-date to the one before. On each, it finds the lowest stock
// price at which exercise pays. Above that price, the value is a line in the stock price, and its
// share of the value on the date before has a closed form. Below it, the value is known at the
// points of a Gauss-Legendre rule, and a sum takes it to the date before. Dividends follow
// docs/pde-numerical-contract.md.
namespace dp::fast {

// The price, with all Greeks if they are wanted. They are exact derivatives. The time is
// proportional to the number of dividends. Throws std::invalid_argument like checked().
template <bool greeks>
[[nodiscard]] Quote<greeks> stepped_call(const ExpiryTerms& terms, double spot, double strike,
                                         double volatility);
extern template Quote<false> stepped_call<false>(const ExpiryTerms&, double, double, double);
extern template Quote<true> stepped_call<true>(const ExpiryTerms&, double, double, double);

// What the pricer decides for a call. While the spot or the volatility changes, the price can only
// jump where one of these changes.
struct CallChoices {
    std::uint32_t exercised;                           // a bit for each ex-date with exercise
    std::array<std::uint16_t, most_dividends> points;  // on each ex-date
    [[nodiscard]] bool operator==(const CallChoices&) const = default;
};
[[nodiscard]] CallChoices call_choices(const ExpiryTerms& terms, double spot, double strike,
                                       double volatility);

}  // namespace dp::fast
