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
#include <string>

#include "methods.hpp"
#include "rows.hpp"

namespace {

void run(const std::string& name, const std::string& setting, const bool with_greeks) {
    const dp::fast::FlushDenormals flush;
    const Method method = find_method(name, setting).make();
    write_numbers(result_rows(method, read_rows(), with_greeks));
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
