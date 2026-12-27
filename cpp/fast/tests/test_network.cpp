// Tests of the pricer that uses a small network (task 10B). The models in tests/models have random
// weights. python/tests/ml/american_network_models.py wrote them.

#include <stdlib.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <utility>

#include "../src/model_file.hpp"
#include "../src/sha256.hpp"
#include "check.hpp"
#include "dp/black_scholes.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/contract_file.hpp"
#include "dp/fast/network.hpp"

namespace {

namespace fs = std::filesystem;
using dp::OptionType;
using dp::fast::Contract;
using dp::fast::Greeks;
using dp::fast::NetworkPricer;

constexpr OptionType put = OptionType::put;
constexpr OptionType call = OptionType::call;
const std::vector<std::string> forms{"corrects_first_guess", "whole_boundary",
                                     "corrects_shared_curve", "premium"};

fs::path model(const std::string& form) { return fs::path(DP_FAST_MODELS) / form; }

std::string read(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// Loading a model compares it with Python on its test vectors, so this is the main test.
void test_models_give_the_results_of_python() {
    for (const std::string& form : forms) {
        const dp::fast::Model file = dp::fast::read_model(model(form));
        NetworkPricer pricer(model(form));
        expect_true(pricer.weights() == file.weights.size(), "number of weights, " + form);
        int exercised = 0;
        for (const Contract& contract : file.test_contracts) {
            expect_true(pricer.covers(contract), "the test contracts are in the trained range");
            Greeks result{};
            pricer.greeks({&contract, 1U}, &result);
            exercised += static_cast<int>(std::abs(result.delta) == 1.0);
        }
        const int count = static_cast<int>(file.test_contracts.size());
        expect_true(count >= 48 && exercised > 0 && exercised < count, "varied test vectors");
    }
}

// A copy of a model that a test can change.
class Copy {
   public:
    explicit Copy(const std::string& form) {
        // A new folder every time, because several builds may run this test at once.
        std::string name = (fs::temp_directory_path() / "dp_fast_model_XXXXXX").string();
        if (mkdtemp(name.data()) == nullptr) {
            throw std::runtime_error("cannot make a folder for a test");
        }
        folder_ = name;
        for (const auto& file : fs::directory_iterator(model(form))) {
            write(file.path().filename().string(), read(file.path()));
        }
    }
    Copy(const Copy&) = delete;
    Copy& operator=(const Copy&) = delete;
    ~Copy() {
        std::error_code ignored;
        fs::remove_all(folder_, ignored);
    }
    void write(const std::string& name, const std::string& content) const {
        std::ofstream(folder_ / name, std::ios::binary) << content;
    }
    // Replaces a line of the manifest, or removes it, and makes the digest right again.
    void set(const std::string& name, const std::string& value) const {
        std::string text = read(folder_ / "manifest.txt");
        text.erase(text.rfind("sha256 "));
        const std::size_t start = ("\n" + text).find("\n" + name + " ");
        const std::size_t end = start == std::string::npos ? start : text.find('\n', start) + 1U;
        if (start != std::string::npos) {
            text.erase(start, end - start);
        }
        if (!value.empty()) {
            text += name + " " + value + "\n";
        }
        write("manifest.txt", text + "sha256 " + dp::fast::sha256(text) + "\n");
    }
    void set_file(const std::string& name, const std::string& content) const {
        write(name, content);
        set(name.substr(0, name.find('.')) + "_sha256", dp::fast::sha256(content));
    }
    [[nodiscard]] const fs::path& folder() const { return folder_; }

   private:
    fs::path folder_;
};

void expect_refused(const Copy& copy, const std::string& message) {
    expect_throws<std::runtime_error>([&] { NetworkPricer pricer(copy.folder()); }, message);
}

void test_changed_files_are_refused() {
    for (const std::string& form : forms) {
        for (const std::string name : {"manifest.txt", "weights.bin", "test_vectors.csv"}) {
            const Copy copy(form);
            NetworkPricer unchanged(copy.folder());
            const std::string content = read(copy.folder() / name);
            for (const std::size_t place : {std::size_t{0}, content.size() / 2U}) {
                std::string changed = content;
                changed[place] = static_cast<char>(changed[place] ^ 1);
                copy.write(name, changed);
                expect_refused(copy, "one changed bit in " + name);
            }
            copy.write(name, content.substr(0, content.size() - 1U));
            expect_refused(copy, "a missing byte in " + name);
            copy.write(name, "");
            expect_refused(copy, "an empty " + name);
            fs::remove(copy.folder() / name);
            expect_refused(copy, "no " + name);
        }
    }
}

// The digests are right here, but the model is not one that this program can use.
void test_other_models_are_refused() {
    for (const auto& [name, value] : std::vector<std::pair<std::string, std::string>>{
             {"format", "american-network/2"},
             {"form", "corrects_second_guess"},
             {"form", "premium"},
             {"inputs", "a b m v"},
             {"activation", "tanh"},
             {"number_format", "float64"},
             {"widths", "4 13 20 8"},
             {"widths", "4 13 7"},
             {"widths", "4 13.5 20 7"},
             {"widths", "4 14 20 7"},
             {"input_low", "0 0 0"},
             {"input_low", "9 9 9 9"},
             {"input_low", "nan 0 0 0"},
             {"largest_deviation", "five"},
             {"largest_deviation", "5 6"},
             {"largest_deviation", "-5"},
             {"largest_deviation", "5e"},
             {"largest_deviation", "5 -"},
             {"stratum", "straddle 0 1 0 1 0 1 0 1 0 1"},
             {"stratum", "put 0 1 0 1"},
             {"stratum", "put -1 1 2 1 0 0.1 0 0.1 0.1 0.5"},
             {"stratum", "put -1 1 0 1 0 0.1 0 0.1 0.1 0.5"},
             {"stratum", "put -1 1 1 2 0 0.1 0 0.1 -0.1 0.5"},
             {"colour", "blue"}}) {
        const Copy copy("corrects_first_guess");
        copy.set(name, value);
        expect_refused(copy, name + " " + value);
    }
    for (const std::string name : {"form", "widths", "input_high", "weights_sha256", "commit"}) {
        const Copy copy("corrects_first_guess");
        copy.set(name, "");
        expect_refused(copy, "no " + name);
    }
    // Test vectors that would not test the network, or that hold an impossible contract.
    for (const std::string contract : {"put,100.0,100.0,1.0,0.05,0.02,2.5,9.0,-0.4,30.0",
                                       "put,-100.0,100.0,1.0,0.05,0.02,0.2,7.0,-0.4,30.0"}) {
        const Copy copy("corrects_first_guess");
        copy.set_file("test_vectors.csv",
                      read(copy.folder() / "test_vectors.csv") + contract + "\n");
        expect_refused(copy, "the test vector " + contract);
    }
    for (const std::string& form : forms) {
        const Copy copy(form);
        const std::string weights = read(copy.folder() / "weights.bin");
        copy.set_file("weights.bin", weights + std::string(4, '\0'));
        expect_refused(copy, "one weight too many");
        std::string wrong = weights;
        wrong.replace(0, 4, std::string("\0\0\xc0\x7f", 4));
        copy.set_file("weights.bin", wrong);
        expect_refused(copy, "a weight that is not a number");
        // Every weight has its place: other weights give other results than those of Python.
        copy.set_file("weights.bin", weights.substr(4) + weights.substr(0, 4));
        expect_refused(copy, "weights in another order");
        copy.set_file("weights.bin", weights);
        NetworkPricer unchanged(copy.folder());
    }
}

void test_a_batch_gives_the_same_prices_as_single_contracts() {
    const double tolerance = dp::fast::portable ? 0.0 : 1e-12;
    for (const std::string& form : forms) {
        NetworkPricer pricer(model(form));
        std::vector<Contract> contracts = dp::fast::read_model(model(form)).test_contracts;
        // ALO prices these, because no training data has such a volatility.
        for (const std::size_t place : {3U, 4U, 11U, 20U}) {
            contracts[place].input.volatility = 2.0;
        }
        // Chains of strikes too, which keep their boundary, and both types in turn.
        const std::vector<Contract> alone = contracts;
        for (const double factor : {1.02, 0.97}) {
            for (Contract contract : alone) {
                contract.input.strike *= factor;
                contracts.insert(contracts.end() - 1, contract);
            }
        }
        std::vector<double> prices(contracts.size());
        std::vector<Greeks> results(contracts.size());
        pricer.price(contracts, prices.data());
        pricer.greeks(contracts, results.data());
        for (std::size_t index = 0; index < contracts.size(); ++index) {
            double price = 0.0;
            Greeks greeks{};
            pricer.price({&contracts[index], 1U}, &price);
            pricer.greeks({&contracts[index], 1U}, &greeks);
            const double largest = tolerance * contracts[index].input.spot;
            const std::string label = form + ", contract " + std::to_string(index);
            expect_near(prices[index], price, largest, "price, " + label);
            expect_near(results[index].price, price, largest, "price with Greeks, " + label);
            expect_near(results[index].delta, greeks.delta, tolerance, "delta, " + label);
            expect_near(results[index].vega, greeks.vega, 1e3 * largest, "vega, " + label);
        }
    }
}

// Outside the trained range, the pricer must say so and use the method behind the training labels.
void test_the_trained_range() {
    const auto check = [](const NetworkPricer& pricer, const Contract& contract,
                          const bool expected, const std::string& message) {
        expect_true(pricer.covers(contract) == expected, message);
    };
    const Contract good{put, {100.0, 100.0, 1.0, 0.05, 0.02, 0.2}};
    const auto changed = [&](const auto& change) {
        Contract contract = good;
        change(contract.input);
        return contract;
    };
    using Input = dp::VanillaOptionInput;
    const Contract wild = changed([](Input& each) { each.volatility = 1.4; });
    const Contract longer = changed([](Input& each) { each.maturity = 6.0; });
    const Contract dear = changed([](Input& each) { each.rate = 0.4; });
    const Contract calm = changed([](Input& each) { each.volatility = 0.01; });
    // Rate, yield, and variance over the whole life are those of a contract with three years left.
    const Contract scaled =
        changed([](Input& each) { each = {100.0, 100.0, 6.0, 0.02, 0.01, 0.2 / std::sqrt(2.0)}; });
    const Contract far = changed([](Input& each) { each.strike = 400.0; });
    Contract no_dividends = wild;
    no_dividends.type = call;
    no_dividends.input.dividend_yield = 0.0;

    dp::fast::AloPricer alo({16, 10, 16, 96});
    for (const std::string& form : forms) {
        NetworkPricer pricer(model(form));
        check(pricer, good, true, "a common contract, " + form);
        check(pricer, scaled, true, "a contract with a common boundary, " + form);
        // Only the network without a boundary has the spot as an input.
        check(pricer, far, form != "premium", "a strike far away, " + form);
        check(pricer, no_dividends, true, "a call without dividends, " + form);
        for (const Contract& contract : {wild, longer, dear, calm}) {
            check(pricer, contract, false, "a contract outside the range, " + form);
            Greeks actual{};
            Greeks expected{};
            double price = 0.0;
            pricer.greeks({&contract, 1U}, &actual);
            pricer.price({&contract, 1U}, &price);
            alo.greeks({&contract, 1U}, &expected);
            expect_true(actual.price == expected.price && actual.delta == expected.delta &&
                            actual.vega == expected.vega && price == expected.price,
                        "ALO prices it, " + form);
        }
        // Cheaper settings of ALO were far off here.
        const Contract hard{put, {100.0, 100.0, 10.0, 0.2, 0.08, 0.01}};
        check(pricer, hard, false, "a low volatility for many years, " + form);
        Greeks reference{};
        Greeks actual{};
        dp::fast::AloPricer(dp::fast::alo_reference).greeks({&hard, 1U}, &reference);
        pricer.greeks({&hard, 1U}, &actual);
        expect_near(actual.price, reference.price, 1e-5 * hard.input.spot, "a hard contract");

        const auto& input = no_dividends.input;
        Greeks result{};
        pricer.greeks({&no_dividends, 1U}, &result);
        expect_near(result.price, dp::black_scholes(call, input).price, 1e-10 * input.spot,
                    "the European price, " + form);
    }
}

// Every contract from a box of the training data is covered, on its edges and corners too.
void test_all_training_contracts_are_covered() {
    for (const std::string& form : forms) {
        const NetworkPricer pricer(model(form));
        const dp::fast::Model file = dp::fast::read_model(model(form));
        for (const dp::fast::TrainedBox& box : file.trained) {
            for (int corner = 0; corner < 243; ++corner) {
                int digits = corner;
                const auto next = [&](const dp::fast::Interval& interval) {
                    const int digit = std::exchange(digits, digits / 3) % 3;
                    return digit == 0   ? interval.low
                           : digit == 1 ? interval.high
                                        : 0.5 * (interval.low + interval.high);
                };
                Contract contract{box.type,
                                  {100.0, 100.0, next(box.maturity), next(box.rate),
                                   next(box.yield), next(box.volatility)}};
                const double reach = file.largest_deviation * contract.input.volatility *
                                     std::sqrt(contract.input.maturity);
                contract.input.strike =
                    100.0 * std::exp(-std::clamp(next(box.log_moneyness), -reach, reach));
                const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
                const double waiting = contract.type == put ? rate : yield;
                const double other = contract.type == put ? yield : rate;
                if (waiting <= 0.0 && other < waiting) {
                    continue;  // two exercise boundaries, which no pricer accepts
                }
                expect_true(pricer.covers(contract),
                            form + ", corner " + std::to_string(corner) + " of a box");
            }
        }
    }
}

void test_bad_input_is_rejected() {
    for (const std::string& form : forms) {
        NetworkPricer pricer(model(form));
        const Contract good{put, {100.0, 100.0, 1.0, 0.05, 0.02, 0.2}};
        for (const double wrong : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::infinity()}) {
            for (double dp::VanillaOptionInput::*const field :
                 {&dp::VanillaOptionInput::spot, &dp::VanillaOptionInput::strike,
                  &dp::VanillaOptionInput::maturity, &dp::VanillaOptionInput::volatility}) {
                Contract bad = good;
                bad.input.*field = wrong;
                Greeks result{};
                expect_throws<std::invalid_argument>([&] { pricer.greeks({&bad, 1U}, &result); },
                                                     "a bad number, " + form);
            }
        }
        const Contract two_boundaries{put, {100.0, 100.0, 1.0, -0.01, -0.02, 0.2}};
        double price = 0.0;
        expect_throws<std::invalid_argument>([&] { pricer.price({&two_boundaries, 1U}, &price); },
                                             "two exercise boundaries, " + form);
    }
    expect_throws<std::runtime_error>([] { NetworkPricer pricer("no such folder"); },
                                      "a missing model");
}

}  // namespace

int main() {
    return run_tests({
        {"models give the results of Python", test_models_give_the_results_of_python},
        {"changed files are refused", test_changed_files_are_refused},
        {"other models are refused", test_other_models_are_refused},
        {"a batch gives the same prices as single contracts",
         test_a_batch_gives_the_same_prices_as_single_contracts},
        {"the trained range", test_the_trained_range},
        {"all training contracts are covered", test_all_training_contracts_are_covered},
        {"bad input is rejected", test_bad_input_is_rejected},
    });
}
