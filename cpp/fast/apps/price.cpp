// Prices contracts with one method, on one core (task 10B).
//
//     dp_price METHOD SETTING [price-only] < contracts > results
//
// For example: dp_price "Improved ALO" 5/2/8/15, or dp_price Network path/to/model. The names are
// in methods.hpp. rows.hpp describes the input. The output has four doubles per contract: price,
// delta, vega, and 1 if the method covers the contract or 0 if it does not. Outside its trained
// range, the network's pricer uses ALO. Any other method returns no number there. With price-only,
// there is no delta and no vega either, which saves most of the time of a slow method.

#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "methods.hpp"
#include "rows.hpp"

namespace {

void run(const std::string& name, const std::string& setting, const bool with_greeks) {
    const dp::fast::FlushDenormals flush;
    const Method method = find_method(name, setting).make();
    const std::vector<dp::fast::Contract> contracts = read_rows();

    std::vector<std::size_t> places;
    std::vector<dp::fast::Contract> priced;
    std::vector<double> output;
    for (const dp::fast::Contract& contract : contracts) {
        const bool covered = method.covers(contract);
        if (covered || method.any_contract) {
            places.push_back(output.size());
            priced.push_back(contract);
        }
        constexpr double none = std::numeric_limits<double>::quiet_NaN();
        output.insert(output.end(), {none, none, none, covered ? 1.0 : 0.0});
    }
    if (with_greeks) {
        std::vector<dp::fast::Greeks> results(priced.size());
        method.greeks(priced, results.data());
        for (std::size_t index = 0; index < results.size(); ++index) {
            output[places[index]] = results[index].price;
            output[places[index] + 1U] = results[index].delta;
            output[places[index] + 2U] = results[index].vega;
        }
    } else {
        std::vector<double> prices(priced.size());
        method.prices(priced, prices.data());
        for (std::size_t index = 0; index < prices.size(); ++index) {
            output[places[index]] = prices[index];
        }
    }
    write_numbers(output);
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const bool price_only = count == 4 && std::string(arguments[3]) == "price-only";
    if (count != 3 && !price_only) {
        std::cerr << "usage: dp_price METHOD SETTING [price-only] < contracts > results\n";
        return 2;
    }
    try {
        run(arguments[1], arguments[2], !price_only);
    } catch (const std::exception& error) {
        std::cerr << "dp_price: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
