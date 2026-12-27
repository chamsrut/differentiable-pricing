// Tests of the code that dp_time and dp_price share (task 10B).

#include <algorithm>
#include <map>
#include <memory>

#include "../apps/timing.hpp"
#include "check.hpp"
#include "dp/fast/contract_file.hpp"

namespace {

using dp::fast::Contract;
using dp::fast::Greeks;

constexpr TimingPlan quick{3, 0.002, 0.001, 1e-5, true, true};

// Contracts that differ in their spot, which is also their place in the list.
ContractList numbered(const std::size_t count) {
    std::vector<Contract> contracts;
    for (std::size_t index = 0; index < count; ++index) {
        contracts.push_back(
            {dp::OptionType::put, {static_cast<double>(index), 100.0, 1.0, 0.04, 0.01, 0.2}});
    }
    return std::make_shared<const std::vector<Contract>>(std::move(contracts));
}

// How often each contract was priced, by the number of contracts in the call.
using Calls = std::map<std::size_t, std::map<double, int>>;

// A method that takes this long for each contract and remembers what it was given.
Method remember(const std::shared_ptr<Calls>& calls, const double seconds = 0.0) {
    const auto price = [=](const std::span<const Contract> contracts, auto* const) {
        const auto start = std::chrono::steady_clock::now();
        for (const Contract& contract : contracts) {
            expect_true(contract.input.strike == 100.0, "a contract was changed");
            ++(*calls)[contracts.size()][contract.input.spot];
        }
        while (seconds_since(start) < seconds * static_cast<double>(contracts.size())) {
        }
    };
    return {"Remember", "-",
            [=](const auto contracts, double* const prices) { price(contracts, prices); },
            [=](const auto contracts, Greeks* const results) { price(contracts, results); }};
}

void test_a_fast_method_prices_the_whole_list_in_every_round() {
    const auto calls = std::make_shared<Calls>();
    const ContractList contracts = numbered(3 * batch_size + 10);
    const auto timers = time_methods({remember(calls)}, contracts, quick);
    for (const Timers& kind : timers.at(0)) {
        expect_true(kind.contracts == contracts->size(), "all contracts were timed");
        expect_true(kind.one->medians.size() == 3U, "one median per round");
        expect_true(kind.one->times.size() >= 3U * contracts->size(), "every call was timed");
        expect_true(kind.batch->calls == 3U, "only full batches");
    }
    const auto& single = calls->at(1);
    const auto& batches = calls->at(batch_size);
    expect_true(single.size() == contracts->size(), "every contract was priced alone");
    expect_true(batches.size() == 3U * batch_size, "every full batch was priced");
    expect_true(calls->size() == 2U, "no other batch size");
    // Three rounds each for the price alone and with Greeks.
    expect_true(std::ranges::all_of(single, [](const auto& entry) { return entry.second >= 6; }),
                "every round prices every contract");
}

void test_a_slow_method_is_timed_on_fewer_contracts() {
    const auto calls = std::make_shared<Calls>();
    const auto timers = time_methods({remember(calls, 1e-4)}, numbered(1000), quick);
    const Timers& price = timers.at(0)[0];
    // 2 ms per round at 0.1 ms per price.
    expect_true(price.contracts >= 5U && price.contracts <= 20U, "20 contracts at most");
    expect_true(!price.batch.has_value(), "no batches");
    expect_true(calls->at(1).rbegin()->first >= 800.0, "they come from the whole list");
    const double median = quantile(price.one->medians, 0.5);
    expect_true(median >= 0.99e5 && median < 2e5, "0.1 ms per price");
}

void test_a_short_list_fills_a_batch_by_starting_again() {
    const auto calls = std::make_shared<Calls>();
    const auto timers = time_methods({remember(calls)}, numbered(100), quick);
    expect_true(timers.at(0)[0].batch->calls == 1U, "one batch");
    expect_true(calls->at(batch_size).size() == 100U, "with every contract");
}

void test_methods_are_timed_on_the_contracts_that_they_cover() {
    const ContractList contracts = numbered(600);
    const auto calls = std::make_shared<Calls>();
    Method half = remember(calls);
    half.covers = [](const Contract& contract) { return contract.input.spot < 300.0; };
    expect_true(time_methods({half}, contracts, quick).at(0)[0].contracts == 300U, "300 covered");
    expect_true(calls->at(1).size() == 300U, "and no other was priced");
    half.any_contract = true;
    expect_true(time_methods({half}, contracts, quick).at(0)[0].contracts == 600U,
                "a method for any contract is timed on all");
    half.any_contract = false;
    half.covers = [](const Contract&) { return false; };
    expect_throws<std::invalid_argument>([&] { (void)time_methods({half}, contracts, quick); },
                                         "a method that covers nothing");
}

void test_one_kind_of_call_can_be_left_out() {
    TimingPlan plan = quick;
    plan.batch = false;
    const auto calls = std::make_shared<Calls>();
    const auto one = time_methods({remember(calls)}, numbered(300), plan);
    expect_true(one.at(0)[0].one.has_value() && !one.at(0)[0].batch.has_value(), "no batches");
    plan.batch = true;
    plan.one = false;
    const auto batches = time_methods({remember(calls)}, numbered(300), plan);
    expect_true(!batches.at(0)[0].one.has_value() && batches.at(0)[0].batch.has_value(),
                "only batches");
    expect_true(to_json("one", batches.at(0)[0].one) == "\"one\": null", "reported as missing");
}

void test_results_have_a_row_for_every_contract() {
    const auto spot_times = [](const double factor) {
        return each([=](const Contract& contract) { return factor * contract.input.spot; });
    };
    Method half{"Half", "-", spot_times(1.0), each_with_greeks([](const Contract& contract) {
                    return Greeks{contract.input.spot, 2.0, 3.0};
                })};
    half.covers = [](const Contract& contract) { return contract.input.spot >= 2.0; };
    const std::vector<Contract> contracts = *numbered(4);
    const double none = std::numeric_limits<double>::quiet_NaN();
    const auto check = [&](const bool with_greeks, const std::vector<double>& expected) {
        const std::vector<double> rows = result_rows(half, contracts, with_greeks);
        expect_true(rows.size() == expected.size(), "four numbers per contract");
        for (std::size_t index = 0; index < rows.size(); ++index) {
            expect_true(rows[index] == expected[index] ||
                            (std::isnan(rows[index]) && std::isnan(expected[index])),
                        "number " + std::to_string(index));
        }
    };
    check(true, {none, none, none, 0, none, none, none, 0, 2, 2, 3, 1, 3, 2, 3, 1});
    check(false, {none, none, none, 0, none, none, none, 0, 2, none, none, 1, 3, none, none, 1});
    half.any_contract = true;
    check(true, {0, 2, 3, 0, 1, 2, 3, 0, 2, 2, 3, 1, 3, 2, 3, 1});
    check(false, {0, none, none, 0, 1, none, none, 0, 2, none, none, 1, 3, none, none, 1});
}

void test_real_pricers_take_a_plausible_time() {
    const auto contracts = std::make_shared<const std::vector<Contract>>(
        dp::fast::read_contracts(std::string(DP_FAST_DATA) + "/random.csv").contracts);
    std::vector<Method> methods;
    for (const auto& [name, setting] :
         {std::pair<std::string, std::string>{"Improved ALO", "5/2/8/15"},
          {"Boundary table", "30x15x12"},
          {"Boundary table", "40x20x16 without first guess"},
          {"Network", std::string(DP_FAST_MODELS) + "/corrects_first_guess"},
          {"Extrapolated tree", "128"},
          {"QD+", "-"}}) {
        methods.push_back(find_method(name, setting).make());
    }
    const auto timers = time_methods(methods, contracts, quick);
    for (std::size_t index = 0; index < methods.size(); ++index) {
        const auto& [price, both] = timers[index];
        const double alone = quantile(price.one->medians, 0.5);
        const double with_greeks = quantile(both.one->medians, 0.5);
        expect_true(alone > 10.0 && alone < 1e6, methods[index].name + " took a plausible time");
        expect_true(with_greeks > alone, methods[index].name + " needs longer with Greeks");
    }
}

}  // namespace

int main() {
    return run_tests({
        {"a fast method prices the whole list in every round",
         test_a_fast_method_prices_the_whole_list_in_every_round},
        {"a slow method is timed on fewer contracts",
         test_a_slow_method_is_timed_on_fewer_contracts},
        {"a short list fills a batch by starting again",
         test_a_short_list_fills_a_batch_by_starting_again},
        {"methods are timed on the contracts that they cover",
         test_methods_are_timed_on_the_contracts_that_they_cover},
        {"one kind of call can be left out", test_one_kind_of_call_can_be_left_out},
        {"results have a row for every contract", test_results_have_a_row_for_every_contract},
        {"real pricers take a plausible time", test_real_pricers_take_a_plausible_time},
    });
}
