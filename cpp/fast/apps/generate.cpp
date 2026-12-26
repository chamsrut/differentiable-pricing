// Writes the contracts and labels of one part of a dataset to standard output (task 10A).
//
// scripts/generate_american_dataset.py runs this program once per part. Standard input holds the
// request, one setting per line. With --build, it prints how it was compiled instead. Every row of
// the output is eleven doubles: type (0 for a put, 1 for a call), spot, strike, maturity, rate,
// dividend yield, volatility, price, delta, vega, and the number of the stratum. The output is the
// same on every x86-64 machine with AVX2.

#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dp/fast/alo.hpp"
#include "sampling.hpp"

namespace {

static_assert(dp::fast::portable, "link dp_fast_portable, or files differ between machines");

struct Request {
    std::uint64_t seed;
    std::uint64_t partition;
    std::uint64_t first_row;
    std::size_t rows;
    double largest_deviation;
    dp::fast::AloSettings label;
    std::vector<Stratum> strata;
};

[[nodiscard]] Request read_request(std::istream& stream) {
    Request request{};
    int settings = 0;
    for (std::string name; stream >> name; ++settings) {
        if (name == "seed") {
            stream >> request.seed;
        } else if (name == "partition") {
            stream >> request.partition;
        } else if (name == "first_row") {
            stream >> request.first_row;
        } else if (name == "rows") {
            stream >> request.rows;
        } else if (name == "largest_deviation") {
            stream >> request.largest_deviation;
        } else if (name == "alo") {
            auto& [nodes, iterations, boundary_points, price_points] = request.label;
            stream >> nodes >> iterations >> boundary_points >> price_points;
        } else if (name == "stratum") {
            Stratum stratum{};
            std::string type;
            stream >> stratum.weight >> type;
            stratum.puts = type != "call";
            stratum.calls = type != "put";
            for (Range* const range :
                 {&stratum.spot, &stratum.log_moneyness, &stratum.maturity, &stratum.rate,
                  &stratum.dividend_yield, &stratum.volatility}) {
                stream >> range->low >> range->high;
            }
            request.strata.push_back(stratum);
        } else {
            throw std::runtime_error("unknown setting: " + name);
        }
        if (!stream) {
            throw std::runtime_error("cannot read the value of " + name);
        }
    }
    if (request.strata.empty() || settings != static_cast<int>(6U + request.strata.size())) {
        throw std::runtime_error("the request is incomplete");
    }
    return request;
}

void run() {
    const Request request = read_request(std::cin);
    const dp::fast::FlushDenormals flush;

    std::vector<dp::fast::Contract> contracts;
    std::vector<double> strata;
    for (std::size_t row = 0; row < request.rows; ++row) {
        const Sample drawn =
            sample(request.strata, request.largest_deviation,
                   RowRandom(request.seed, request.partition, request.first_row + row));
        contracts.push_back(drawn.contract);
        strata.push_back(static_cast<double>(drawn.stratum));
    }
    std::vector<dp::fast::Greeks> labels(contracts.size());
    dp::fast::AloPricer(request.label).greeks(contracts, labels.data());

    std::vector<double> output;
    for (std::size_t row = 0; row < contracts.size(); ++row) {
        const auto& [type, input] = contracts[row];
        const auto& [price, delta, vega] = labels[row];
        if (!std::isfinite(price + delta + vega)) {
            throw std::runtime_error("a label is not a finite number");
        }
        output.insert(output.end(), {type == dp::OptionType::put ? 0.0 : 1.0, input.spot,
                                     input.strike, input.maturity, input.rate, input.dividend_yield,
                                     input.volatility, price, delta, vega, strata[row]});
    }
    if (std::fwrite(output.data(), sizeof(double), output.size(), stdout) != output.size() ||
        std::fflush(stdout) != 0) {
        throw std::runtime_error("cannot write the output");
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    if (count == 2 && std::string(arguments[1]) == "--build") {
        std::cout << "GCC " << __VERSION__ << ", " << DP_FAST_FLAGS << '\n';
        return 0;
    }
    try {
        run();
    } catch (const std::exception& error) {
        std::cerr << "dp_generate: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
