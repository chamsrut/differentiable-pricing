#pragma once

#include "dividend_dates.hpp"
#include "dividend_model.hpp"
#include "dividend_pricer.hpp"
#include "dividend_quote.hpp"
#include "dividend_range.hpp"
#include "dp/option.hpp"

// American puts and calls on stocks with cash dividends, for any contract (task 10C).
//
// Puts come from the network, and calls from the steps in call_steps.hpp. Where dividend_range.hpp
// does not allow that, the PDE takes over. It is several hundred times slower.
namespace dp::fast {

template <bool greeks>
struct OptionQuote {
    Quote<greeks> quote;
    double share;  // of the fast pricer, from 0 to 1. The PDE has the rest
};

// From the PDE alone. Its Greeks but delta are changes for shifted inputs.
template <bool greeks>
[[nodiscard]] Quote<greeks> pde_quote(dp::OptionType type, const ExpiryTerms& terms, double spot,
                                      double strike, double volatility);
extern template Quote<false> pde_quote<false>(dp::OptionType, const ExpiryTerms&, double, double,
                                              double);
extern template Quote<true> pde_quote<true>(dp::OptionType, const ExpiryTerms&, double, double,
                                            double);

class DividendOptionPricer {
   public:
    // Throws like DividendPricer.
    explicit DividendOptionPricer(const DividendModel& model)
        : puts_(model), range_(model.promised, model.trained) {}

    // How much the fast pricer counts, from 0 to 1.
    template <bool greeks>
    [[nodiscard]] ShareNumber<greeks> share(const dp::OptionType type, const ExpiryTerms& terms,
                                            const double spot, const double strike,
                                            const double volatility) const {
        // The formulas are not made for anything else, see checked().
        if (terms.rate <= terms.borrow || terms.dividends.size() > most_dividends) {
            return {};
        }
        return type == dp::OptionType::call
                   ? share_of_steps<greeks>(terms, spot, strike, volatility)
                   : range_.share<greeks>(terms, spot, strike, volatility);
    }

    // Throws std::invalid_argument if an input makes no sense. That includes a negative rate or
    // borrow cost, for which no pricer here is made.
    template <bool greeks>
    [[nodiscard]] OptionQuote<greeks> quote(dp::OptionType type, const ExpiryTerms& terms,
                                            double spot, double strike, double volatility) const;

   private:
    DividendPricer puts_;
    PutRange range_;
};
extern template OptionQuote<false> DividendOptionPricer::quote<false>(dp::OptionType,
                                                                      const ExpiryTerms&, double,
                                                                      double, double) const;
extern template OptionQuote<true> DividendOptionPricer::quote<true>(dp::OptionType,
                                                                    const ExpiryTerms&, double,
                                                                    double, double) const;

}  // namespace dp::fast
