#include <algorithm>
#include <functional>
#include <limits>
#include <span>
#include <tuple>
#include <utility>

#include "check.hpp"
#include "dp/binomial_tree.hpp"
#include "dp/black_scholes.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/approximations.hpp"
#include "dp/fast/contract_file.hpp"
#include "dp/fast/pde.hpp"
#include "dp/fast/table.hpp"
#include "dp/fast/trees.hpp"
#include "dp/finite_difference_pde.hpp"

namespace {

using dp::OptionType;
using dp::fast::AloPricer;
using dp::fast::Contract;
using dp::fast::Greeks;

// The setting behind the training labels.
constexpr dp::fast::AloSettings label_setting{16, 10, 16, 96};

constexpr OptionType put = OptionType::put;
constexpr OptionType call = OptionType::call;

struct List {
    std::string name;
    std::vector<Contract> contracts;
    std::vector<double> quantlib;
};

const std::vector<List>& lists() {
    static const std::vector<List> result = [] {
        std::vector<List> all;
        for (const std::string name : {"random", "near_boundary", "chain", "stress"}) {
            auto file = dp::fast::read_contracts(std::string(DP_FAST_DATA) + "/" + name + ".csv");
            all.push_back({name, std::move(file.contracts), std::move(file.prices)});
        }
        return all;
    }();
    return result;
}

// Every `stride`-th contract of the random list and of the one near the exercise boundary.
std::vector<Contract> subset(const std::size_t stride) {
    std::vector<Contract> result;
    for (const std::size_t list : {0U, 1U}) {
        const auto& contracts = lists()[list].contracts;
        for (std::size_t index = 0; index < contracts.size(); index += stride) {
            result.push_back(contracts[index]);
        }
    }
    return result;
}

// Prices are compared after dividing by this.
double unit(const Contract& contract) {
    return contract.input.spot * std::exp(-contract.input.dividend_yield * contract.input.maturity);
}

double exercise_value(const Contract& contract) {
    const double gain = contract.input.spot - contract.input.strike;
    return std::max(contract.type == call ? gain : -gain, 0.0);
}

std::string describe(const Contract& contract) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    char text[200];
    std::snprintf(text, sizeof(text), "%s S=%g K=%g T=%g r=%g q=%g v=%g",
                  contract.type == put ? "put" : "call", spot, strike, maturity, rate, yield,
                  volatility);
    return text;
}

std::vector<double> alo(const std::vector<Contract>& contracts,
                        const dp::fast::AloSettings& settings = dp::fast::alo_reference) {
    std::vector<double> prices(contracts.size());
    AloPricer(settings).price(contracts, prices.data());
    return prices;
}

using BatchPricer = std::function<void(std::span<const Contract>, double*)>;

const dp::fast::PriceTable& table() {
    static const dp::fast::PriceTable result(
        {dp::fast::Axis{-5.2, 5.2, 41}, dp::fast::Axis{0.0, 2.8, 12}, dp::fast::Axis{-2.8, 2.8, 24},
         dp::fast::Axis{0.0025, 1.4, 12}});
    return result;
}

std::vector<std::pair<std::string, BatchPricer>> batch_pricers() {
    return {
        {"European floor", dp::fast::european_floor},
        {"Bjerksund-Stensland", dp::fast::bjerksund_stensland},
        {"QD+", dp::fast::qd_plus},
        {"table", [](const std::span<const Contract> contracts,
                     double* const prices) { table().price(contracts, prices); }},
        {"ALO", [](const std::span<const Contract> contracts,
                   double* const prices) { AloPricer({8, 6, 8, 24}).price(contracts, prices); }},
    };
}

void test_tree_matches_the_existing_engine() {
    for (const List& list : lists()) {
        for (const auto& [steps, stride] :
             {std::pair{16, 1U}, {17, 1U}, {64, 1U}, {255, 1U}, {1024, 1U}, {4096, 20U}}) {
            std::vector<Contract> contracts;
            std::vector<dp::CrrPriceRequest> requests;
            for (std::size_t index = 0; index < list.contracts.size(); index += stride) {
                contracts.push_back(list.contracts[index]);
                requests.push_back({contracts.back().type, dp::ExerciseStyle::american,
                                    contracts.back().input, static_cast<std::size_t>(steps)});
            }
            const auto expected = dp::crr_price_batch(requests, 4);
            for (std::size_t index = 0; index < requests.size(); ++index) {
                const Contract& contract = contracts[index];
                expect_near(dp::fast::crr_tree(contract, steps), expected[index].price,
                            1e-12 * contract.input.spot,
                            std::to_string(steps) + " steps, " + describe(contract));
            }
        }
    }
}

void test_alo_matches_quantlib() {
    for (const List& list : lists()) {
        const auto prices = alo(list.contracts);
        for (std::size_t index = 0; index < prices.size(); ++index) {
            expect_near(prices[index], list.quantlib[index], 1e-8 * unit(list.contracts[index]),
                        list.name + ", " + describe(list.contracts[index]));
        }
    }
}

// Three methods with nothing in common but the model: an integral equation, a lattice, and a grid.
void test_independent_methods_agree() {
    const auto contracts = subset(20);
    std::vector<Greeks> expected(contracts.size());
    AloPricer(dp::fast::alo_reference).greeks(contracts, expected.data());
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const Contract& contract = contracts[index];
        const double price = expected[index].price;
        const Greeks tree = dp::fast::extrapolated_tree_greeks(contract, 8192);
        const dp::fast::PdeSettings settings{800, 256};
        const auto grid = dp::fast::pde(contract, settings);
        const Greeks grid_greeks = dp::fast::pde_greeks(contract, settings);
        const std::string label = describe(contract);
        expect_near(tree.price, price, 5e-6 * unit(contract), "tree price, " + label);
        expect_near(grid.price, price, 5e-6 * unit(contract), "grid price, " + label);
        expect_near(tree.delta, expected[index].delta, 2e-4, "tree delta, " + label);
        expect_near(grid.delta, expected[index].delta, 1e-3, "grid delta, " + label);
        expect_near(tree.vega, expected[index].vega, 1e-3 * unit(contract), "tree vega, " + label);
        expect_near(grid_greeks.vega, expected[index].vega, 2e-3 * unit(contract),
                    "grid vega, " + label);
        expect_true(grid.mixed_steps == 0, "one exercise boundary, " + label);
        expect_near(dp::fast::averaged_tree(contract, 1024), price, 2e-4 * unit(contract),
                    "averaged tree, " + label);
        expect_near(dp::fast::averaged_tree_greeks(contract, 1024).delta, expected[index].delta,
                    2e-3, "averaged tree delta, " + label);
    }
}

void test_no_early_exercise_means_the_european_price() {
    const std::vector<Contract> contracts{
        {call, {100, 110, 1.0, 0.05, 0.0, 0.2}},     // no dividends to exercise for
        {call, {100, 60, 0.02, 0.0, 0.0, 0.3}},      // nothing earned or lost by waiting
        {put, {100, 130, 2.0, 0.0, 0.03, 0.25}},     // no interest on the strike
        {put, {100, 105, 0.5, -0.02, 0.01, 0.4}},    // a cost to holding the strike
        {put, {100, 100, 0.003, -0.01, 0.05, 0.1}},  // the same, one day before expiry
    };
    for (const Contract& contract : contracts) {
        const auto expected = dp::black_scholes(contract.type, contract.input);
        const std::string label = describe(contract);
        for (const auto& [name, price] : batch_pricers()) {
            double value = 0.0;
            price({&contract, 1U}, &value);
            expect_near(value, expected.price, 1e-13 * contract.input.spot, name + ", " + label);
        }
        Greeks greeks{};
        AloPricer({8, 6, 8, 24}).greeks({&contract, 1U}, &greeks);
        expect_near(greeks.delta, expected.delta, 1e-13, "delta, " + label);
        expect_near(greeks.vega, expected.vega, 1e-12 * contract.input.spot, "vega, " + label);
    }
}

void test_deep_in_the_money_options_are_exercised() {
    for (const Contract& contract : {Contract{put, {50, 150, 1.0, 0.05, 0.01, 0.2}},
                                     Contract{call, {150, 50, 1.0, 0.02, 0.08, 0.2}},
                                     Contract{put, {100, 104, 0.003, 0.06, 0.0, 0.1}}}) {
        const std::string label = describe(contract);
        for (const auto& [name, price] : batch_pricers()) {
            if (name == "table" && !table().covers(contract)) {
                continue;
            }
            double value = 0.0;
            price({&contract, 1U}, &value);
            // The table interpolates between exercised and held prices, so it can end just above.
            expect_near(value, exercise_value(contract), name == "table" ? 1e-3 : 1e-12,
                        name + ", " + label);
        }
        const double sign = contract.type == call ? 1.0 : -1.0;
        Greeks solved{};
        AloPricer(dp::fast::alo_reference).greeks({&contract, 1U}, &solved);
        for (const Greeks& greeks : {solved, dp::fast::pde_greeks(contract, {200, 64}),
                                     dp::fast::extrapolated_tree_greeks(contract, 256)}) {
            // The grid interpolates between its nodes, which leaves about 1e-8 of spot.
            expect_near(greeks.price, exercise_value(contract), 1e-7 * contract.input.spot,
                        "price, " + label);
            expect_near(greeks.delta, sign, 1e-4, "delta, " + label);
            expect_near(greeks.vega, 0.0, 1e-7, "vega, " + label);
        }
    }
}

void test_a_batch_gives_the_same_prices_as_single_contracts() {
    // To the last bit in the portable build, and to rounding where operations may be fused.
    const double tolerance = dp::fast::portable ? 0.0 : 1e-12;
    for (const auto& [name, price] : batch_pricers()) {
        for (const std::size_t list : {0U, 1U, 2U}) {
            std::vector<Contract> contracts = lists()[list].contracts;
            if (name == "table") {
                std::erase_if(contracts,
                              [](const Contract& contract) { return !table().covers(contract); });
            }
            // Sizes that are not whole vectors too.
            for (const std::size_t size : {std::size_t{3}, contracts.size() - 1U}) {
                std::vector<double> together(size);
                price(std::span(contracts).first(size), together.data());
                for (std::size_t index = 0; index < size; ++index) {
                    double alone = 0.0;
                    price({&contracts[index], 1U}, &alone);
                    expect_near(together[index], alone, tolerance * contracts[index].input.spot,
                                name + ", " + describe(contracts[index]));
                }
            }
        }
    }
}

// Delta and vega at small distances from the strike at which a coarse setting starts to exercise.
// The value of holding does not quite meet the exercise value there. A vega from two prices on
// opposite sides of that small jump would be far off.
void test_greeks_next_to_the_boundary() {
    AloPricer pricer(label_setting);
    AloPricer reference(dp::fast::alo_reference);
    const auto greeks = [](AloPricer& alo_pricer, const Contract& contract) {
        Greeks result{};
        alo_pricer.greeks({&contract, 1U}, &result);
        return result;
    };
    int tested = 0;
    for (const Contract& contract : subset(20)) {
        const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
        const auto in_the_money_by = [&](const double log_moneyness) {
            Contract moved = contract;
            moved.input.strike =
                spot * std::exp(contract.type == put ? log_moneyness : -log_moneyness);
            return moved;
        };
        const double exercised_delta = contract.type == put ? -1.0 : 1.0;
        const auto exercised = [&](const double log_moneyness) {
            const double delta = greeks(pricer, in_the_money_by(log_moneyness)).delta;
            return std::abs(delta - exercised_delta) < 1e-12;
        };
        double low = 0.0;
        double high = 4.0;
        if ((contract.type == put ? rate : yield) <= 0.0 || !exercised(high)) {
            continue;
        }
        for (int step = 0; step < 50; ++step) {
            const double middle = 0.5 * (low + high);
            (exercised(middle) ? high : low) = middle;
        }
        for (const double distance : {-1e-5, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2}) {
            const Contract moved =
                in_the_money_by(low - distance * volatility * std::sqrt(maturity));
            const Greeks actual = greeks(pricer, moved);
            const Greeks expected = greeks(reference, moved);
            const std::string label = std::to_string(distance) + " away, " + describe(moved);
            const double scale = unit(moved);
            expect_near(actual.price, expected.price, 3e-6 * scale, "price " + label);
            expect_near(actual.delta, expected.delta, 3e-4 * scale / spot, "delta " + label);
            expect_near(actual.vega, expected.vega, 3e-4 * scale, "vega " + label);
            ++tested;
        }
        // Where holding and exercising are worth the same, their deltas and vegas are equal too.
        const Contract moved = in_the_money_by(low - 1e-6 * volatility * std::sqrt(maturity));
        const Greeks held = greeks(pricer, moved);
        const std::string label = "at the boundary, " + describe(moved);
        expect_near(held.price, std::abs(moved.input.strike - spot), 3e-6 * spot, "price " + label);
        expect_near(held.delta, exercised_delta, 1e-4, "delta " + label);
        expect_near(held.vega, 0.0, 1e-4 * spot, "vega " + label);
    }
    expect_true(tested > 200, "enough contracts have a boundary");
}

// The benchmark takes price errors from the Greeks, so both functions must return the same price.
void test_greeks_come_with_the_same_price() {
    AloPricer pricer({8, 6, 8, 24});
    for (const Contract& contract : subset(25)) {
        const std::string label = describe(contract);
        double price = 0.0;
        Greeks greeks{};
        pricer.price({&contract, 1U}, &price);
        pricer.greeks({&contract, 1U}, &greeks);
        expect_true(price == greeks.price, "ALO, " + label);
        expect_true(dp::fast::averaged_tree(contract, 64) ==
                        dp::fast::averaged_tree_greeks(contract, 64).price,
                    "tree, " + label);
        expect_true(dp::fast::extrapolated_tree(contract, 64) ==
                        dp::fast::extrapolated_tree_greeks(contract, 64).price,
                    "smoothed tree, " + label);
        expect_true(dp::fast::pde(contract, {100, 32}).price ==
                        dp::fast::pde_greeks(contract, {100, 32}).price,
                    "grid, " + label);
    }
}

// One call solves the boundary of a chain once per option type, and three times for the Greeks. The
// next call must solve it again, or repeated timings of one chain would leave out the solution.
void test_a_boundary_is_kept_within_one_call_only() {
    const auto& chain = lists()[2].contracts;
    std::vector<double> prices(chain.size());
    std::vector<Greeks> greeks(chain.size());
    AloPricer pricer({8, 6, 8, 24});
    pricer.price(chain, prices.data());
    pricer.price(chain, prices.data());
    expect_true(pricer.solved_boundaries() == 4, "two boundaries per call");
    pricer.greeks(chain, greeks.data());
    expect_true(pricer.solved_boundaries() == 10, "six more for the Greeks");
}

void test_a_kept_boundary_changes_nothing() {
    // The chain reuses one boundary per option type. Contracts from the random list between them
    // must neither use it nor spoil it.
    const auto& chain = lists()[2].contracts;
    const auto& others = lists()[0].contracts;
    std::vector<Contract> mixed;
    for (std::size_t index = 0; index < chain.size(); ++index) {
        mixed.push_back(chain[(index * 37U) % chain.size()]);
        if (index % 5U == 0U) {
            mixed.push_back(others[index]);
        }
    }
    std::vector<Greeks> together(mixed.size());
    AloPricer({8, 6, 8, 24}).greeks(mixed, together.data());
    for (std::size_t index = 0; index < mixed.size(); ++index) {
        Greeks alone{};
        AloPricer({8, 6, 8, 24}).greeks({&mixed[index], 1U}, &alone);
        expect_true(together[index].price == alone.price && together[index].delta == alone.delta &&
                        together[index].vega == alone.vega,
                    describe(mixed[index]));
    }
}

void test_formulas_and_table_stay_close() {
    const auto& contracts = lists()[0].contracts;
    const auto exact = alo(contracts);
    std::vector<double> floor(contracts.size());
    std::vector<double> bjerksund(contracts.size());
    std::vector<double> qd(contracts.size());
    std::vector<double> tabulated(contracts.size());
    dp::fast::european_floor(contracts, floor.data());
    dp::fast::bjerksund_stensland(contracts, bjerksund.data());
    dp::fast::qd_plus(contracts, qd.data());
    table().price(contracts, tabulated.data());
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const double scale = unit(contracts[index]);
        const std::string label = describe(contracts[index]);
        expect_true(floor[index] <= exact[index] + 1e-9 * scale,
                    "floor is a lower bound, " + label);
        expect_true(bjerksund[index] <= exact[index] + 1e-9 * scale,
                    "Bjerksund-Stensland is a lower bound, " + label);
        expect_true(bjerksund[index] >= floor[index] - 1e-9 * scale,
                    "Bjerksund-Stensland is above the floor, " + label);
        expect_near(qd[index], exact[index], 5e-3 * scale, "QD+, " + label);
        expect_near(tabulated[index], exact[index], 1e-3 * scale, "table, " + label);
    }
}

// C(S, K, r, q) = P(K, S, q, r). ALO uses this, so it is checked on the methods that do not.
void test_call_and_put_symmetry() {
    for (const Contract& contract : subset(50)) {
        const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
        const Contract mirror{contract.type == put ? call : put,
                              {strike, spot, maturity, yield, rate, volatility}};
        const std::string label = describe(contract);
        expect_near(dp::fast::extrapolated_tree(mirror, 1024),
                    dp::fast::extrapolated_tree(contract, 1024), 1e-5 * unit(contract),
                    "tree, " + label);
        expect_near(dp::fast::pde(mirror, {800, 256}).price,
                    dp::fast::pde(contract, {800, 256}).price, 5e-6 * unit(contract),
                    "grid, " + label);
    }
}

void test_unusual_inputs() {
    const std::vector<Contract> contracts{
        {put, {100, 100, 1.0, 0.04, 0.04, 0.2}},         // equal rate and yield
        {put, {100, 105, 1.0, 0.0, -0.03, 0.2}},         // a zero rate and a negative yield
        {call, {100, 95, 1.0, -0.03, 0.0, 0.2}},         // its mirror image
        {put, {100, 100, 1.0 / 365.0, 0.05, 0.0, 0.1}},  // one day
        {put, {100, 101, 2.0, 0.001, 0.0, 0.05}},        // almost no interest
        {put, {100, 99, 3.0, 0.12, 0.0, 0.05}},          // interest dominates
        {call, {100, 99, 3.0, 0.0, 0.12, 0.05}},         // dividends dominate
        {put, {100, 120, 1.0, 0.02, 0.10, 0.3}},         // the boundary starts far from the strike
        {put, {100, 100, 1.0, -0.01, 0.0, 0.2}},         // no early exercise
    };
    const auto exact = alo(contracts);
    const auto label_quality = alo(contracts, label_setting);
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const Contract& contract = contracts[index];
        const std::string label = describe(contract);
        // The limit for training labels.
        expect_near(label_quality[index], exact[index], 1e-6 * unit(contract), "ALO, " + label);
        // Close to the exercise boundary the lattice and the grid converge slowly.
        expect_near(dp::fast::extrapolated_tree(contract, 8192), exact[index],
                    1e-5 * unit(contract), "tree, " + label);
        expect_near(dp::fast::pde(contract, {800, 256}).price, exact[index], 1e-5 * unit(contract),
                    "grid, " + label);
        expect_true(exact[index] >= exercise_value(contract), "worth its exercise, " + label);
    }
}

double existing_pde(const Contract& contract, const std::vector<dp::CashDividend>& dividends) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    const dp::PdeContract request{contract.type,
                                  dp::ExerciseStyle::american,
                                  spot,
                                  strike,
                                  0.0,
                                  maturity,
                                  volatility,
                                  yield,
                                  {{0.0, maturity}, {0.0, -rate * maturity}},
                                  dp::CashDividendSchedule::declared(dividends),
                                  dp::SettlementConvention::physical,
                                  100.0};
    return dp::finite_difference_price(request, {800, 400, 4.0 * strike, 2, 1e-11, 1.2, 200'000})
        .price;
}

void test_cash_dividends() {
    struct Case {
        Contract contract;
        std::vector<dp::CashDividend> dividends;
    };
    for (const auto& [contract, dividends] :
         {Case{{put, {100, 104, 0.5, 0.05, 0.0, 0.2}}, {{0.2, 0.6}, {0.45, 0.6}}},
          Case{{call, {100, 92, 0.25, 0.04, 0.0, 0.18}}, {{0.24, 1.5}}},
          Case{{call, {100, 95, 1.0, 0.03, 0.02, 0.25}}, {{0.3, 2.0}, {0.8, 2.0}}}}) {
        const std::string label = describe(contract);
        const auto result = dp::fast::pde(contract, {400, 128}, dividends);
        expect_near(result.price, existing_pde(contract, dividends), 2e-5 * contract.input.spot,
                    "existing engine, " + label);
        expect_near(result.price, dp::fast::pde(contract, {1600, 512}, dividends).price,
                    3e-6 * contract.input.spot, "finer grid, " + label);
        expect_true(result.mixed_steps == 0, "one exercise boundary, " + label);
    }

    // Just before the dividend this call is certainly exercised: the dividend exceeds everything
    // that waiting could gain. It is then worth a European call that expires on the ex-date.
    const Contract contract{call, {100, 70, 0.5, 0.03, 0.0, 0.2}};
    const std::vector<dp::CashDividend> large{{0.25, 20.0}};
    dp::VanillaOptionInput until_ex_date = contract.input;
    until_ex_date.maturity = 0.25;
    expect_near(dp::fast::pde(contract, {800, 256}, large).price,
                dp::black_scholes(call, until_ex_date).price, 1e-5 * contract.input.spot,
                "exercised before a large dividend");

    // A dividend too small to matter changes nothing.
    const std::vector<dp::CashDividend> tiny{{0.25, 1e-9}};
    expect_near(dp::fast::pde(contract, {400, 128}, tiny).price,
                dp::fast::pde(contract, {400, 128}).price, 2e-6 * contract.input.spot,
                "a tiny dividend");
}

void test_bad_input_is_rejected() {
    using std::invalid_argument;
    const Contract good{put, {100, 100, 1.0, 0.05, 0.02, 0.2}};
    auto pricers = batch_pricers();
    const auto one = [](auto price) {
        return [price](const std::span<const Contract> contracts, double* const prices) {
            prices[0] = price(contracts[0]);
        };
    };
    pricers.emplace_back("tree", one([](const Contract& contract) {
                             return dp::fast::averaged_tree(contract, 64);
                         }));
    pricers.emplace_back("smoothed tree", one([](const Contract& contract) {
                             return dp::fast::extrapolated_tree(contract, 64);
                         }));
    pricers.emplace_back("grid", one([](const Contract& contract) {
                             return dp::fast::pde(contract, {200, 64}).price;
                         }));
    using Input = dp::VanillaOptionInput;
    constexpr double infinity = std::numeric_limits<double>::infinity();
    for (const auto& [name, field, positive] : {std::tuple{"spot", &Input::spot, true},
                                                {"strike", &Input::strike, true},
                                                {"maturity", &Input::maturity, true},
                                                {"rate", &Input::rate, false},
                                                {"yield", &Input::dividend_yield, false},
                                                {"volatility", &Input::volatility, true}}) {
        std::vector<double> wrong{std::nan(""), infinity, -infinity};
        if (positive) {
            wrong.insert(wrong.end(), {0.0, -0.2});
        }
        for (const double value : wrong) {
            Contract bad = good;
            bad.input.*field = value;
            for (const auto& [pricer, price] : pricers) {
                double result = 0.0;
                expect_throws<invalid_argument>(
                    [&] { price({&bad, 1U}, &result); },
                    pricer + ", " + name + " = " + std::to_string(value));
            }
        }
    }
    expect_throws<invalid_argument>(
        [] { return dp::fast::pde({put, {100, 100, 1.0, 0.05, 0.0, 1e-5}}, {200, 64}); },
        "a volatility that would need millions of grid points");

    // The table must not extrapolate, not even for one contract among others.
    const Contract wild{put, {100, 100, 4.0, 0.05, 0.02, 1.5}};
    const std::vector<Contract> pair{good, wild};
    expect_true(table().covers(good) && !table().covers(wild), "the table knows its axes");
    for (const auto& contracts : {std::span(pair), std::span(pair).last(1)}) {
        std::vector<double> prices(contracts.size());
        expect_throws<invalid_argument>([&] { table().price(contracts, prices.data()); },
                                        "a contract outside the axes of the table");
    }
    // A call without dividends is never exercised early, so it needs no table.
    const std::vector<Contract> calls{{call, {100, 100, 4.0, 0.05, 0.0, 1.5}}, good};
    std::vector<double> prices(calls.size());
    expect_true(table().covers(calls[0]), "a call without dividends");
    table().price(calls, prices.data());

    // A put with q < r < 0 has two exercise boundaries. So has its mirror image.
    const Contract two_boundaries{put, {100, 100, 1.0, -0.01, -0.02, 0.2}};
    const Contract mirrored{call, {100, 100, 1.0, -0.02, -0.01, 0.2}};
    for (const Contract& contract : {two_boundaries, mirrored}) {
        for (const auto& [name, price] : batch_pricers()) {
            double value = 0.0;
            expect_throws<invalid_argument>([&] { price({&contract, 1U}, &value); },
                                            "two exercise boundaries, " + name);
        }
    }

    expect_throws<invalid_argument>([] { AloPricer({1, 8, 8, 8}); }, "too few ALO nodes");
    expect_throws<invalid_argument>([&] { return dp::fast::pde(good, {8, 64}); }, "a tiny grid");
    const std::vector<dp::CashDividend> late{{1.0, 1.0}};
    const std::vector<dp::CashDividend> unsorted{{0.5, 1.0}, {0.25, 1.0}};
    expect_throws<invalid_argument>([&] { return dp::fast::pde(good, {200, 64}, late); },
                                    "a dividend at expiry");
    expect_throws<invalid_argument>([&] { return dp::fast::pde(good, {200, 64}, unsorted); },
                                    "unsorted dividends");
    // With so few steps the lattice cannot reproduce the drift: a probability would leave (0, 1).
    expect_throws<invalid_argument>(
        [] { return dp::fast::crr_tree({put, {100, 100, 3.0, 0.12, 0.0, 0.05}}, 8); },
        "a coarse tree");
    expect_throws<invalid_argument>(
        [] {
            dp::fast::PriceTable({dp::fast::Axis{-5, 5, 3}, dp::fast::Axis{0, 2, 8},
                                  dp::fast::Axis{-2, 2, 8}, dp::fast::Axis{0.01, 1, 8}});
        },
        "a table with too few points");
    expect_throws<std::runtime_error>([] { return dp::fast::read_contracts("no such file"); },
                                      "a missing contract file");
}

}  // namespace

int main() {
    return run_tests({
        {"tree matches the existing engine", test_tree_matches_the_existing_engine},
        {"ALO matches QuantLib", test_alo_matches_quantlib},
        {"independent methods agree", test_independent_methods_agree},
        {"no early exercise", test_no_early_exercise_means_the_european_price},
        {"deep in the money", test_deep_in_the_money_options_are_exercised},
        {"batch and single", test_a_batch_gives_the_same_prices_as_single_contracts},
        {"kept boundary", test_a_kept_boundary_changes_nothing},
        {"boundary within a call", test_a_boundary_is_kept_within_one_call_only},
        {"next to the boundary", test_greeks_next_to_the_boundary},
        {"price with Greeks", test_greeks_come_with_the_same_price},
        {"formulas and table", test_formulas_and_table_stay_close},
        {"symmetry", test_call_and_put_symmetry},
        {"unusual inputs", test_unusual_inputs},
        {"cash dividends", test_cash_dividends},
        {"bad input", test_bad_input_is_rejected},
    });
}
