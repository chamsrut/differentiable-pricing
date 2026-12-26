#include "dp/fast/contract_file.hpp"

#include <array>
#include <charconv>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace dp::fast {
namespace {

[[nodiscard]] double number(const std::string_view text, const std::string& line) {
    double value = 0.0;
    const char* const end = text.data() + text.size();
    const auto [stopped, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || stopped != end) {
        throw std::runtime_error("cannot read a number in the line: " + line);
    }
    return value;
}

}  // namespace

ContractFile read_contracts(const std::filesystem::path& path) {
    std::ifstream stream(path);
    std::string line;
    if (!std::getline(stream, line)) {
        throw std::runtime_error("cannot read " + path.string());
    }
    ContractFile file;
    while (std::getline(stream, line)) {
        std::vector<std::string_view> columns;
        std::string_view rest = line;
        for (std::size_t comma = 0; comma != std::string_view::npos;) {
            comma = rest.find(',');
            columns.push_back(rest.substr(0, comma));
            rest.remove_prefix(comma == std::string_view::npos ? rest.size() : comma + 1U);
        }
        if (columns.size() < 7U || (columns[0] != "put" && columns[0] != "call")) {
            throw std::runtime_error("cannot read a contract in the line: " + line);
        }
        std::array<double, 6> inputs{};
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            inputs[index] = number(columns[index + 1U], line);
        }
        const auto [spot, strike, maturity, rate, yield, volatility] = inputs;
        file.contracts.push_back({columns[0] == "put" ? dp::OptionType::put : dp::OptionType::call,
                                  {spot, strike, maturity, rate, yield, volatility}});
        if (columns.size() > 7U) {
            file.prices.push_back(number(columns[7], line));
        }
    }
    if (file.contracts.empty() ||
        (!file.prices.empty() && file.prices.size() != file.contracts.size())) {
        throw std::runtime_error("no contracts, or prices for only some, in " + path.string());
    }
    return file;
}

}  // namespace dp::fast
