#include "dividend_option.hpp"

#include <algorithm>
#include <stdexcept>

#include "call_steps.hpp"
#include "dp/fast/math.hpp"
#include "dp/fast/pde.hpp"
#include "validate.hpp"

namespace dp::fast {
namespace {

// Outside the range of the network, prices from this grid had an RMSE of 3e-7 of the spot, and the
// largest error was 3e-6.
constexpr PdeSettings grid{800, 400};

void check(const Contract& contract, const ExpiryTerms& terms) {
    validate(contract);
    if (!(terms.rate >= 0.0 && terms.borrow >= 0.0)) {
        throw std::invalid_argument("no pricer for a negative rate or borrow cost");
    }
    double before = 0.0;
    for (const auto [date, amount] : terms.dividends) {
        if (!(date > before && date < terms.maturity && amount > 0.0)) {
            throw std::invalid_argument(
                "dividends must be positive, sorted, and paid before expiry");
        }
        before = date;
    }
}

// Both quotes, each with its share. The share changes with the inputs, too.
[[nodiscard]] double mix(const double share, const double fast, const double slow, double) {
    return share * fast + (1.0 - share) * slow;
}
[[nodiscard]] AllGreeks mix(const ShareNumber<true>& share, const AllGreeks& fast,
                            const AllGreeks& slow, const double spot) {
    const double gap = fast.price - slow.price;
    const auto with = [&](const double left, const double right, const double slope) {
        return share.value * left + (1.0 - share.value) * right + slope * gap;
    };
    const double by_spot = share.spot[0] / spot;
    const double curve = (share.spot[1] - share.spot[0]) / (spot * spot);
    return {with(fast.price, slow.price, 0.0),
            with(fast.delta, slow.delta, by_spot),
            with(fast.gamma, slow.gamma, curve) + 2.0 * by_spot * (fast.delta - slow.delta),
            with(fast.vega, slow.vega, share.others[1]),
            with(fast.theta, slow.theta, share.others[date_input]),
            with(fast.rho, slow.rho, share.others[0])};
}

}  // namespace

template <bool greeks>
Quote<greeks> pde_quote(const dp::OptionType type, const ExpiryTerms& terms, const double spot,
                        const double strike, const double volatility) {
    const auto solve = [&](const double at, const double rate, const double sigma) {
        return pde({type, {at, strike, terms.maturity, rate, terms.borrow, sigma}}, grid,
                   terms.dividends);
    };
    const PdeResult here = solve(spot, terms.rate, volatility);
    if constexpr (!greeks) {
        return here.price;
    } else {
        const double sign = type == dp::OptionType::call ? 1.0 : -1.0;
        if (here.price - sign * (spot - strike) <= 1e-9 * strike) {
            return {here.price, sign, 0.0, 0.0, 0.0, 0.0};  // exercised
        }
        // The delta may change quickly before the first ex-date, but a move has to be longer than a
        // step of the grid.
        const double first =
            terms.dividends.empty() ? terms.maturity : terms.dividends.front().ex_time;
        const double move =
            volatility * std::max(0.1 * square_root(first), 0.03 * square_root(terms.maturity));
        const double gamma = (solve(spot * (1.0 + move), terms.rate, volatility).delta -
                              solve(spot * (1.0 - move), terms.rate, volatility).delta) /
                             (2.0 * move * spot);
        const double more = 0.01 * volatility;
        const double vega = (solve(spot, terms.rate, volatility + more).price -
                             solve(spot, terms.rate, volatility - more).price) /
                            (2.0 * more);
        const double low = std::max(terms.rate - 1e-4, 0.0);
        const double high = terms.rate + 1e-4;
        const double rho =
            (solve(spot, high, volatility).price - solve(spot, low, volatility).price) /
            (high - low);
        const double spread = volatility * spot;
        const double theta = terms.rate * here.price -
                             (terms.rate - terms.borrow) * spot * here.delta -
                             0.5 * spread * spread * gamma;
        return {here.price, here.delta, gamma, vega, theta, rho};
    }
}
template Quote<false> pde_quote<false>(dp::OptionType, const ExpiryTerms&, double, double, double);
template Quote<true> pde_quote<true>(dp::OptionType, const ExpiryTerms&, double, double, double);

template <bool greeks>
OptionQuote<greeks> DividendOptionPricer::quote(const dp::OptionType type, const ExpiryTerms& terms,
                                                const double spot, const double strike,
                                                const double volatility) const {
    check({type, {spot, strike, terms.maturity, terms.rate, terms.borrow, volatility}}, terms);
    const auto fast_share = share<greeks>(type, terms, spot, strike, volatility);
    const double part = jet::value(fast_share);
    if (!(part > 0.0)) {
        return {pde_quote<greeks>(type, terms, spot, strike, volatility), 0.0};
    }
    const Quote<greeks> fast = type == dp::OptionType::call
                                   ? stepped_call<greeks>(terms, spot, strike, volatility)
                                   : puts_.quote<greeks>(terms, spot, strike, volatility);
    if (part >= 1.0) {
        return {fast, 1.0};
    }
    const Quote<greeks> slow = pde_quote<greeks>(type, terms, spot, strike, volatility);
    return {mix(fast_share, fast, slow, spot), part};
}
template OptionQuote<false> DividendOptionPricer::quote<false>(dp::OptionType, const ExpiryTerms&,
                                                               double, double, double) const;
template OptionQuote<true> DividendOptionPricer::quote<true>(dp::OptionType, const ExpiryTerms&,
                                                             double, double, double) const;

}  // namespace dp::fast
