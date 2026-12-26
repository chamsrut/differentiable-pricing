#include "dp/fast/approximations.hpp"

#include "batch.hpp"
#include "unit_put.hpp"

namespace dp::fast {
namespace {

// Halley steps for the QD+ boundary. Two leave an error far below that of the approximation.
constexpr int qd_plus_steps = 2;

}  // namespace

void european_floor(const std::span<const Contract> contracts, double* const prices) {
    price_batch(contracts, prices,
                []<class V>(V, V, V, V, V, V, const V held, auto) { return held; });
}

void qd_plus(const std::span<const Contract> contracts, double* const prices) {
    price_batch(contracts, prices,
                []<class V>(const V log_spot, const V spot, const V maturity, const V rate,
                            const V yield, const V volatility, const V held, auto) {
                    const QdPlus<V> approximation(rate, yield, volatility, maturity);
                    const V boundary = approximation.boundary(qd_plus_steps);
                    return spot > boundary ? held + approximation.premium(log_spot, boundary)
                                           : 1.0 - spot;
                });
}

void bjerksund_stensland(const std::span<const Contract> contracts, double* const prices) {
    price_batch(
        contracts, prices,
        []<class V>(const V log_spot, const V spot, const V maturity, const V rate, const V yield,
                    const V volatility, V, auto) {
            // The published formula is for a call. By symmetry this put is a call on a spot of
            // one with the strike `spot`, and its rate and yield are swapped.
            const V carry = yield - rate;
            const V variance = volatility * volatility;
            const V deviation = volatility * square_root(maturity);
            const V half = carry / variance - 0.5;
            const V beta = square_root(half * half + 2.0 * yield / variance) - half;
            const V highest = beta / (beta - 1.0) * spot;
            const V lowest = maximum(spot, yield / rate * spot);
            const V range = highest - lowest;
            const V decay =
                minimum(V{} - (carry * maturity + 2.0 * deviation) * lowest / range, V{});
            const V trigger = lowest + range * (1.0 - exponential(decay));
            const V log_trigger = logarithm(trigger);

            // phi(gamma, level): value of receiving spot^gamma at expiry if the spot is then
            // below the level and has not reached the trigger.
            const auto phi = [&](const V gamma, const V growth, const V log_level) {
                const V d = (log_level - (carry + (gamma - 0.5) * variance) * maturity) / deviation;
                const V kappa = 2.0 * carry / variance + 2.0 * gamma - 1.0;
                return growth * (normal(d).cdf - exponential(kappa * log_trigger) *
                                                     normal(d - 2.0 * log_trigger / deviation).cdf);
            };
            const V one = constant<V>(1.0);
            const V stock = exponential(V{} - rate * maturity);
            const V cash = exponential(V{} - yield * maturity);
            const V alpha = (trigger - spot) * exponential(V{} - beta * log_trigger);
            const V value = alpha * (1.0 - phi(beta, one, log_trigger)) +
                            phi(one, stock, log_trigger) - phi(one, stock, log_spot) -
                            spot * (phi(V{}, cash, log_trigger) - phi(V{}, cash, log_spot));
            return trigger > 1.0 ? value : 1.0 - spot;
        });
}

}  // namespace dp::fast
