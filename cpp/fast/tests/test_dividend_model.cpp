// Tests of the model file for puts on stocks with cash dividends (task 10C). The models in
// tests/models have random weights, except the trained one, which saw a few seconds of training.
// python/tests/ml/american_dividend_models.py wrote them.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../apps/problem_rows.hpp"
#include "../src/dividend_model.hpp"
#include "../src/dividend_plain_network.hpp"
#include "../src/dividend_pricer.hpp"
#include "check.hpp"
#include "model_copy.hpp"

namespace {

using dp::fast::AllGreeks;
using dp::fast::DividendModel;
using dp::fast::DividendPricer;
using dp::fast::DividendTest;
using dp::fast::PlainDividendPricer;

const std::vector<std::string> names{"dividends_32", "dividends_48", "dividends_96",
                                     "dividends_trained"};
const std::string plain = "dividends_plain";  // the control, a network without the formula
const std::vector<std::string> all_names{names[0], names[1], names[2], names[3], plain};

std::filesystem::path model(const std::string& name) {
    return std::filesystem::path(DP_FAST_MODELS) / name;
}

// Both throw std::runtime_error if there is anything wrong with the model.
void load(const std::string& name, const std::filesystem::path& folder) {
    const DividendModel file = dp::fast::read_dividend_model(folder);
    if (name == plain) {
        static_cast<void>(PlainDividendPricer(file));
    } else {
        static_cast<void>(DividendPricer(file));
    }
}
void expect_refused(const std::string& name, const ModelCopy& copy, const std::string& message) {
    expect_throws<std::runtime_error>([&] { load(name, copy.folder()); }, name + ": " + message);
}

// Loading a model compares it with Python on its test vectors, so this is the main test.
void models_give_the_results_of_python() {
    for (const std::string& name : names) {
        const DividendModel file = dp::fast::read_dividend_model(model(name));
        const DividendPricer pricer(file);
        std::size_t exercised = 0;
        std::size_t never_today = 0;
        std::size_t most = 0;
        std::size_t fewest = file.tests.front().problem.dividends.size();
        double largest_difference = 0.0;
        for (const DividendTest& test : file.tests) {
            const auto& problem = test.problem;
            const dp::fast::ExpiryTerms terms{problem.rate, problem.yield, problem.maturity,
                                              problem.dividends};
            const auto put = pricer.put<true>(terms, test.spot, 1.0, problem.volatility);
            const AllGreeks all = put.quote();
            exercised += all.delta == -1.0 ? 1U : 0U;
            never_today += put.exercise_pays() ? 0U : 1U;
            most = std::max(most, problem.dividends.size());
            fewest = std::min(fewest, problem.dividends.size());
            // A price without Greeks takes other code.
            const double price =
                pricer.put<false>(terms, test.spot, 1.0, problem.volatility).quote();
            expect_near(price, all.price, 2e-7 * test.spot, name + ": price without Greeks");
            // Twice the strike, the spot, and the dividends give twice the price and theta.
            auto doubled = problem.dividends;
            for (auto& dividend : doubled) {
                dividend.amount *= 2.0;
            }
            const AllGreeks twice =
                pricer
                    .put<true>({problem.rate, problem.yield, problem.maturity, doubled},
                               2.0 * test.spot, 2.0, problem.volatility)
                    .quote();
            expect_near(twice.price, 2.0 * all.price, 1e-6, name + ": another strike");
            expect_near(twice.theta, 2.0 * all.theta, 1e-4, name + ": theta for another strike");
            largest_difference =
                std::max(largest_difference, std::abs(all.price - test.expected.price));
        }
        expect_true(largest_difference < 2e-7, name + ": prices of Python");
        expect_true(file.tests.size() >= 60U && exercised > 0U && never_today > 0U &&
                        fewest == 0U && most == dp::fast::most_dividends,
                    name + ": varied test vectors");
    }
}

void the_plain_network_gives_the_results_of_python() {
    const DividendModel file = dp::fast::read_dividend_model(model(plain));
    const PlainDividendPricer pricer(file);
    std::size_t exercised = 0;
    for (const auto& [problem, spot, expected] : file.tests) {
        const dp::fast::ExpiryTerms terms{problem.rate, problem.yield, problem.maturity,
                                          problem.dividends};
        const AllGreeks all = pricer.quote<true>(terms, spot, 1.0, problem.volatility);
        exercised += all.delta == -1.0 ? 1U : 0U;
        // The European price is in single precision.
        expect_near(all.price, expected.price, 1e-7, "price of the plain network");
        expect_near(all.gamma, expected.gamma, 1e-5 * (1.0 + all.gamma), "gamma of the network");
        expect_near(all.theta, expected.theta, 1e-6, "theta of the plain network");
        expect_near(pricer.quote<false>(terms, spot, 1.0, problem.volatility), all.price, 2e-7,
                    "price of the plain network without Greeks");
        auto doubled = problem.dividends;
        for (auto& dividend : doubled) {
            dividend.amount *= 2.0;
        }
        const AllGreeks twice =
            pricer.quote<true>({problem.rate, problem.yield, problem.maturity, doubled}, 2.0 * spot,
                               2.0, problem.volatility);
        expect_near(twice.price, 2.0 * all.price, 1e-7, "plain network, another strike");
        expect_near(twice.gamma, 0.5 * all.gamma, 1e-5 * (1.0 + all.gamma), "its gamma");
    }
    expect_true(exercised > 0U && exercised < file.tests.size(), "held and exercised puts");
}

void changed_files_are_refused() {
    for (const std::string& name : all_names) {
        const ModelCopy copy(model(name));
        load(name, copy.folder());
        copy.damage_each_file(
            [&](const std::string& damage) { expect_refused(name, copy, damage); });
        load(name, copy.folder());
    }
}

// The digests are right here, but the model is not one that this program can use.
void other_models_are_refused() {
    const std::string range = "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18";
    for (const auto& [name, value] :
         std::vector<std::pair<std::string, std::string>>{{"format", "american-dividend-network/2"},
                                                          {"form", "premium"},
                                                          {"form", "value_of_early_exercise"},
                                                          {"widths", "33"},
                                                          {"widths", "48"},
                                                          {"widths", "0"},
                                                          {"widths", "-32"},
                                                          {"widths", "32.5"},
                                                          {"widths", "32 32"},
                                                          {"widths", "1e30"},
                                                          {"widths", "many"},
                                                          {"activation", "tanh"},
                                                          {"activation", "x/sqrt(1+x^2)"},
                                                          {"promised", range},
                                                          {"trained", range + " 19 20"},
                                                          {"trained", range + " nan"},
                                                          {"trained", range + " 19x"},
                                                          {"number_format", "float64"},
                                                          {"colour", "blue"}}) {
        const ModelCopy copy(model("dividends_32"));
        copy.set(name, value);
        expect_refused(names[0], copy, name + " " + value);
    }
    for (const std::string name : {"format", "limits", "form", "widths", "promised", "trained",
                                   "weights_sha256", "test_vectors_sha256"}) {
        const ModelCopy copy(model("dividends_32"));
        copy.set(name, "");
        expect_refused(names[0], copy, "no " + name);
        // The lines have an order.
        copy.set(name, "x");
        expect_refused(names[0], copy, name + " at the end");
    }
}

void other_plain_networks_are_refused() {
    for (const auto& [name, value] :
         std::vector<std::pair<std::string, std::string>>{{"form", "corrects_start_curve"},
                                                          {"widths", "6"},
                                                          {"widths", "8 6"},
                                                          {"widths", "6 9"},
                                                          {"widths", "6 8 1"},
                                                          {"widths", "0 8"},
                                                          {"activation", "tanh"},
                                                          {"activation", "sqrt(1+x^2)"}}) {
        const ModelCopy copy(model(plain));
        copy.set(name, value);
        expect_refused(plain, copy, name + " " + value);
    }
}

void other_weights_are_refused() {
    for (const std::string& name : all_names) {
        const ModelCopy copy(model(name));
        const std::string weights = copy.read("weights.bin");
        const auto refuse = [&](const std::string& other, const std::string& message) {
            copy.set_file("weights.bin", other);
            expect_refused(name, copy, message);
        };
        refuse(weights + std::string(4, '\0'), "one weight too many");
        refuse(weights.substr(4), "one weight missing");
        refuse(weights + "x", "a part of a weight");
        refuse("", "no weights");
        std::string wrong = weights;
        wrong.replace(0, 4, std::string("\0\0\xc0\x7f", 4));
        refuse(wrong, "a weight that is not a number");
        // Every weight has its place: other weights give other results than those of Python.
        refuse(weights.substr(4) + weights.substr(0, 4), "weights in another order");
        copy.set_file("weights.bin", weights);
        load(name, copy.folder());
    }
}

void other_test_vectors_are_refused() {
    const ModelCopy copy(model("dividends_32"));
    const std::string vectors = copy.read("test_vectors.csv");
    const std::string first_line = vectors.substr(0, vectors.find('\n') + 1U);
    const std::string results = "0.1,-0.5,1.0,0.3,-0.02,-0.4";
    std::string dividends;
    for (int k = 1; k <= 15; ++k) {
        dividends += "," + std::to_string(0.05 * k) + ",0.001";
    }
    for (const auto& [row, message] : std::vector<std::pair<std::string, std::string>>{
             {"1.0,0.05,0.0,0.2,1.0," + results, "results of nothing"},
             {"1.0,-0.05,0.0,0.2,1.0," + results, "a negative rate"},
             {"1.0,0.05,0.0,0.2,1.0," + results + ",0.5", "a date without an amount"},
             {"1.0,0.05,0.0,0.2,1.0," + results + ",1.5,0.01", "a dividend after expiry"},
             {"1.0,0.05,0.0,0.2,1.0," + results + dividends, "fifteen dividends"},
             {"1.0,0.05,0.0,0.2,1.0", "no results"},
             {"1.0,0.05,0.0,0.2,1.0," + results + " ", "a space"},
             {"", "an empty line"}}) {
        copy.set_file("test_vectors.csv", vectors + row + "\n");
        expect_refused(names[0], copy, message);
    }
    copy.set_file("test_vectors.csv", first_line);
    expect_refused(names[0], copy, "no test vectors");
    copy.set_file("test_vectors.csv", vectors);
    load(names[0], copy.folder());
}

// Programs get problems as rows of numbers.
void impossible_rows_are_refused() {
    std::vector<double> row(problem_numbers, 0.01);
    for (const double count : {0.0, 3.0, static_cast<double>(dp::fast::most_dividends)}) {
        row[4] = count;
        const auto size = static_cast<double>(problem_of(row).dividends.size());
        expect_true(size == count, "a good row has another number of dividends");
    }
    const double infinite = std::numeric_limits<double>::infinity();
    for (const double count : {-1.0, 1.5, dp::fast::most_dividends + 1.0, 1e300, infinite,
                               -infinite, std::numeric_limits<double>::quiet_NaN()}) {
        row[4] = count;
        expect_throws<std::runtime_error>([&] { static_cast<void>(problem_of(row)); },
                                          "an impossible number of dividends");
    }
}

}  // namespace

int main() {
    return run_tests({
        {"models_give_the_results_of_python", models_give_the_results_of_python},
        {"the_plain_network_gives_the_results_of_python",
         the_plain_network_gives_the_results_of_python},
        {"changed_files_are_refused", changed_files_are_refused},
        {"other_models_are_refused", other_models_are_refused},
        {"other_plain_networks_are_refused", other_plain_networks_are_refused},
        {"other_weights_are_refused", other_weights_are_refused},
        {"other_test_vectors_are_refused", other_test_vectors_are_refused},
        {"impossible_rows_are_refused", impossible_rows_are_refused},
    });
}
