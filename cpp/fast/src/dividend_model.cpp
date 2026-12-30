#include "dividend_model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "sha256.hpp"

static_assert(std::endian::native == std::endian::little, "model files are little-endian");

namespace dp::fast {
namespace {

// For the reader only.
constexpr std::array<std::string_view, 7> notes{"name",   "dataset", "attempt", "selected_step",
                                                "source", "commit",  "limits"};
constexpr std::size_t range_numbers = 19;

[[nodiscard]] std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// The numbers in a text, which must hold nothing else.
[[nodiscard]] std::vector<double> numbers(const std::string& text, const char separator) {
    std::istringstream stream(text);
    std::vector<double> values;
    for (std::string word; std::getline(stream, word, separator);) {
        double value{};
        const char* const end = word.data() + word.size();
        const auto [stop, error] = std::from_chars(word.data(), end, value);
        if (error != std::errc{} || stop != end || !std::isfinite(value)) {
            throw std::runtime_error("the model needs numbers, not: " + text);
        }
        values.push_back(value);
    }
    return values;
}

class Manifest {
   public:
    explicit Manifest(const std::string& text) {
        // The last line is the digest of everything before it.
        const std::size_t last = text.size() < 2U ? 0U : text.rfind('\n', text.size() - 2U) + 1U;
        if (text.substr(last) != "sha256 " + sha256(text.substr(0, last)) + '\n') {
            throw std::runtime_error("the manifest was changed or is incomplete");
        }
        lines_.str(text.substr(0, last));
    }

    // The value on the next line, which must have this name.
    [[nodiscard]] std::string next(const std::string_view name) {
        std::string line;
        std::getline(lines_, line);
        if (!line.starts_with(std::string(name) + ' ')) {
            throw std::runtime_error("the manifest needs a line with " + std::string(name) +
                                     ", not: " + line);
        }
        return line.substr(name.size() + 1U);
    }
    void require(const std::string_view name, const std::string_view expected) {
        if (next(name) != expected) {
            throw std::runtime_error("this program cannot use the model's " + std::string(name));
        }
    }
    void expect_end() {
        if (lines_.peek() != std::istringstream::traits_type::eof()) {
            throw std::runtime_error("the manifest has lines that this program does not know");
        }
    }

   private:
    std::istringstream lines_;
};

// Spot, rate, yield, volatility, maturity, the six results, and then every ex-date with its amount.
[[nodiscard]] std::vector<DividendTest> read_tests(const std::string& text) {
    constexpr std::size_t fixed = 11;
    std::istringstream lines(text);
    std::string line;
    std::getline(lines, line);  // the names of the columns
    std::vector<DividendTest> tests;
    while (std::getline(lines, line)) {
        const std::vector<double> x = numbers(line, ',');
        if (x.size() < fixed || (x.size() - fixed) % 2U != 0U) {
            throw std::runtime_error("cannot read a test vector: " + line);
        }
        DividendTest& test = tests.emplace_back(DividendTest{
            {x[1], x[2], x[3], x[4], {}}, x[0], {x[5], x[6], x[7], x[8], x[9], x[10]}});
        for (std::size_t place = fixed; place < x.size(); place += 2U) {
            test.problem.dividends.push_back({x[place], x[place + 1U]});
        }
    }
    if (tests.empty()) {
        throw std::runtime_error("the model has no test vectors");
    }
    return tests;
}

}  // namespace

DividendModel read_dividend_model(const std::filesystem::path& folder) {
    Manifest manifest(read_file(folder / "manifest.txt"));
    manifest.require("format", "american-dividend-network/1");
    for (const std::string_view note : notes) {
        static_cast<void>(manifest.next(note));
    }
    DividendModel model{};
    model.form = manifest.next("form");
    for (const double width : numbers(manifest.next("widths"), ' ')) {
        if (!(width >= 1.0 && width <= 1024.0) || width != std::floor(width)) {
            throw std::runtime_error("the manifest gives an impossible number of units");
        }
        model.widths.push_back(static_cast<std::size_t>(width));
    }
    manifest.require("activation",
                     model.form == "corrects_start_curve" ? "sqrt(1+x^2)" : "x/sqrt(1+x^2)");
    model.promised = numbers(manifest.next("promised"), ' ');
    model.trained = numbers(manifest.next("trained"), ' ');
    if (model.promised.size() != range_numbers || model.trained.size() != range_numbers) {
        throw std::runtime_error("the manifest needs two complete ranges");
    }

    const auto checked_file = [&](const std::string& name, const std::string_view setting) {
        std::string bytes = read_file(folder / name);
        if (sha256(bytes) != manifest.next(setting)) {
            throw std::runtime_error(name + " is not the file that the manifest describes");
        }
        return bytes;
    };
    manifest.require("number_format", "float32");
    const std::string bytes = checked_file("weights.bin", "weights_sha256");
    std::vector<float> weights(bytes.size() / sizeof(float));
    if (weights.empty() || weights.size() * sizeof(float) != bytes.size()) {
        throw std::runtime_error("weights.bin is empty or ends within a number");
    }
    std::memcpy(weights.data(), bytes.data(), bytes.size());
    model.weights.assign(weights.begin(), weights.end());
    model.tests = read_tests(checked_file("test_vectors.csv", "test_vectors_sha256"));
    manifest.expect_end();
    return model;
}

}  // namespace dp::fast
