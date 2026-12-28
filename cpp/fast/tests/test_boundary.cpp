// Tests of the pricer that takes its exercise boundary from somewhere else, and of the chosen
// network (task 10B).

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <string_view>
#include <utility>

#include "../src/boundary_pricer.hpp"
#include "../src/quick_math.hpp"
#include "../src/sha256.hpp"
#include "../src/shared_curve.hpp"
#include "../src/unit_put.hpp"
#include "check.hpp"
#include "dp/black_scholes.hpp"
#include "dp/fast/alo.hpp"
#include "dp/fast/boundary.hpp"
#include "dp/fast/contract_file.hpp"
#include "dp/fast/network.hpp"

namespace {

using dp::OptionType;
using dp::fast::alo_boundary;
using dp::fast::AloPricer;
using dp::fast::AloSettings;
using dp::fast::BoundaryPricer;
using dp::fast::BoundarySource;
using dp::fast::Contract;
using dp::fast::Greeks;
using dp::fast::Start;
using dp::fast::Vd;

constexpr AloSettings label_setting{16, 10, 16, 96};
const std::vector<std::pair<Start, std::string>> starts{
    {Start::first_guess, "from the first guess"},
    {Start::shared_curve, "from the shared curve"},
    {Start::expiry, "from the value at expiry"}};

const std::vector<Contract>& list(const std::string_view name) {
    static const auto lists = [] {
        std::map<std::string, std::vector<Contract>, std::less<>> all;
        for (const std::string each : {"random", "near_boundary", "chain", "stress"}) {
            all[each] =
                dp::fast::read_contracts(std::string(DP_FAST_DATA) + "/" + each + ".csv").contracts;
        }
        return all;
    }();
    return lists.find(name)->second;
}

std::string describe(const Contract& contract) {
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    char text[200];
    std::snprintf(text, sizeof(text), "%s S=%g K=%g T=%g r=%g q=%g v=%g",
                  contract.type == OptionType::put ? "put" : "call", spot, strike, maturity, rate,
                  yield, volatility);
    return text;
}

// The unit of the error limits for prices and vegas.
double unit(const Contract& contract) {
    return contract.input.spot * std::exp(-contract.input.dividend_yield * contract.input.maturity);
}

Greeks greeks(BoundaryPricer& pricer, const Contract& contract) {
    Greeks result{};
    pricer.greeks({&contract, 1U}, &result);
    return result;
}

// Prices and deltas only. The vega comes from larger changes of the volatility here.
void test_the_formula_is_that_of_alo() {
    for (const AloSettings& settings :
         {AloSettings{16, 10, 16, 31}, {8, 6, 8, 15}, {7, 4, 8, 23}, {5, 2, 4, 15}}) {
        AloPricer alo(settings);
        BoundaryPricer pricer(alo_boundary(settings, false), 0.0);
        for (const std::string name : {"random", "near_boundary", "chain", "stress"}) {
            const std::vector<Contract>& contracts = list(name);
            std::vector<Greeks> expected(contracts.size());
            std::vector<Greeks> actual(contracts.size());
            alo.greeks(contracts, expected.data());
            pricer.greeks(contracts, actual.data());
            for (std::size_t index = 0; index < contracts.size(); ++index) {
                const std::string label = name + ", " + describe(contracts[index]);
                expect_near(actual[index].price, expected[index].price,
                            1e-10 * unit(contracts[index]), "price, " + label);
                // At a price that is hardly above the exercise value, rounding decides whether the
                // option is exercised.
                if (std::abs(expected[index].delta) != 1.0 &&
                    std::abs(actual[index].delta) != 1.0) {
                    expect_near(actual[index].delta, expected[index].delta, 1e-9,
                                "delta, " + label);
                }
            }
        }
    }
}

// The root mean square error against the reference.
template <class Pricer>
Greeks error(Pricer& pricer, const std::vector<Contract>& contracts) {
    std::vector<Greeks> actual(contracts.size());
    std::vector<Greeks> expected(contracts.size());
    pricer.greeks(contracts, actual.data());
    AloPricer(dp::fast::alo_reference).greeks(contracts, expected.data());
    Greeks squares{};
    for (std::size_t index = 0; index < contracts.size(); ++index) {
        const double scale = unit(contracts[index]);
        squares.price += std::pow((actual[index].price - expected[index].price) / scale, 2);
        squares.delta += std::pow(
            (actual[index].delta - expected[index].delta) * contracts[index].input.spot / scale, 2);
        squares.vega += std::pow((actual[index].vega - expected[index].vega) / scale, 2);
    }
    const auto count = static_cast<double>(contracts.size());
    return {std::sqrt(squares.price / count), std::sqrt(squares.delta / count),
            std::sqrt(squares.vega / count)};
}

void test_single_precision_is_enough_for_a_boundary() {
    const AloSettings settings{8, 6, 8, 15};
    BoundaryPricer exact(alo_boundary(settings, false));
    BoundaryPricer rounded(alo_boundary(settings, true));
    for (const std::string name : {"random", "near_boundary"}) {
        double squares = 0.0;
        for (const Contract& contract : list(name)) {
            double expected = 0.0;
            double actual = 0.0;
            exact.price({&contract, 1U}, &expected);
            rounded.price({&contract, 1U}, &actual);
            expect_near(actual, expected, 3e-7 * unit(contract), describe(contract));
            squares += std::pow((actual - expected) / unit(contract), 2);
        }
        expect_near(std::sqrt(squares / static_cast<double>(list(name).size())), 0.0, 1e-7, name);
    }
}

template <class Pricer>
void expect_accurate(Pricer& pricer, const std::string& name, const Greeks& limits) {
    const auto [price, delta, vega] = error(pricer, list(name));
    expect_near(price, 0.0, limits.price, "price, " + name);
    expect_near(delta, 0.0, limits.delta, "delta, " + name);
    expect_near(vega, 0.0, limits.vega, "vega, " + name);
}

// The boundary of the label method with few price points: what a perfect network would reach. The
// price limits are those of the first gate of task 10B. The others are those of a network.
void test_the_formula_is_accurate_enough() {
    BoundaryPricer pricer(alo_boundary({16, 10, 16, 15}, false));
    expect_accurate(pricer, "random", {3e-7, 1e-4, 2e-4});
    expect_accurate(pricer, "near_boundary", {1e-6, 3e-4, 5e-4});
}

// Loading the network also compares it with Python. The limits are those of task 10B.
void test_the_chosen_network_is_accurate_enough() {
    const std::filesystem::path tests(DP_FAST_MODELS);
    dp::fast::NetworkPricer pricer(tests / "../../models/american-network-v1");
    expect_accurate(pricer, "random", {3e-6, 1e-4, 2e-4});
    expect_accurate(pricer, "near_boundary", {1e-5, 3e-4, 5e-4});
}

// At the boundary, a price is the exercise value and has the same slope, even with a coarse
// boundary. Both the price and its slope go over into the plain formula without a jump.
void test_the_known_error_is_removed() {
    constexpr AloSettings coarse{4, 1, 4, 15};
    const auto source = alo_boundary(coarse, false);
    BoundaryPricer pricer(source);
    BoundaryPricer plain(source, 0.0);
    int tested = 0;
    double largest_plain_error = 0.0;
    for (const Contract& contract : list("near_boundary")) {
        const dp::fast::UnitPut put = dp::fast::unit_put(contract);
        if (!dp::fast::may_exercise_early(put)) {
            continue;
        }
        const double deviation = put.volatility * std::sqrt(put.maturity);
        std::vector<double> gaps(16);
        source->find(dp::fast::scaled(put.rate * put.maturity, put.yield * put.maturity, deviation),
                     gaps.data());
        const auto moved = [&](const double distance) {
            Contract result = contract;
            const double log_moneyness = (distance - gaps.back()) * deviation;
            result.input.strike =
                contract.input.spot *
                std::exp(contract.type == OptionType::put ? -log_moneyness : log_moneyness);
            return result;
        };
        const Contract at = moved(1e-7);
        const double exercise = std::abs(at.input.strike - at.input.spot);
        const double sign = contract.type == OptionType::put ? -1.0 : 1.0;
        const std::string label = describe(at);
        if (exercise > 1e-3 * at.input.spot) {
            expect_near(greeks(pricer, at).price, exercise, 1e-9 * at.input.spot,
                        "price, " + label);
            expect_near(greeks(pricer, at).delta, sign, 1e-4, "delta, " + label);
            largest_plain_error = std::max(largest_plain_error,
                                           std::abs(greeks(plain, at).price - exercise) / unit(at));
            ++tested;
        }
        constexpr double reach = dp::fast::known_error_reach;
        const Greeks inside = greeks(pricer, moved(reach - 1e-6));
        const Greeks outside = greeks(plain, moved(reach - 1e-6));
        expect_near(inside.price, outside.price, 1e-9 * unit(at), "price at the reach, " + label);
        expect_near(inside.delta, outside.delta, 1e-6, "delta at the reach, " + label);
    }
    expect_true(tested > 100, "enough contracts have a boundary");
    expect_true(largest_plain_error > 1e-6, "the coarse boundary has an error to remove");
}

class CountingSource final : public BoundarySource {
   public:
    explicit CountingSource(const int points = 15) : points_(points) {}
    [[nodiscard]] int points() const override { return points_; }
    void find(const dp::fast::Scaled& put, double* const gaps) const override {
        ++count;
        source_->find(put, gaps);
    }
    mutable int count{0};

   private:
    int points_;
    std::shared_ptr<const BoundarySource> source_ = alo_boundary({5, 2, 8, 15}, true);
};

// One call finds the boundary of a chain once per option type, and three times for the Greeks. The
// next call must find it again, or repeated timings of one chain would leave it out.
void test_a_boundary_is_kept_within_one_call_only() {
    const auto source = std::make_shared<CountingSource>();
    BoundaryPricer pricer(source);
    std::vector<Contract> chain = list("chain");
    for (Contract& contract : chain) {
        contract.input.dividend_yield = 0.02;  // so that the calls have a boundary too
    }
    const int types =
        static_cast<int>(
            std::any_of(chain.begin(), chain.end(),
                        [](const Contract& each) { return each.type == OptionType::put; })) +
        static_cast<int>(std::any_of(chain.begin(), chain.end(), [](const Contract& each) {
            return each.type == OptionType::call;
        }));
    std::vector<double> prices(chain.size());
    std::vector<Greeks> results(chain.size());
    for (int call = 1; call <= 2; ++call) {
        source->count = 0;
        pricer.price(chain, prices.data());
        expect_true(source->count == types, "one boundary per type for the prices");
        source->count = 0;
        pricer.greeks(chain, results.data());
        expect_true(source->count == 3 * types, "three boundaries per type for the Greeks");
    }
    for (std::size_t index = 0; index < chain.size(); ++index) {
        double alone = 0.0;
        pricer.price({&chain[index], 1U}, &alone);
        expect_near(prices[index], alone, 1e-12 * chain[index].input.spot, describe(chain[index]));
        expect_near(results[index].price, alone, 1e-12 * chain[index].input.spot,
                    "with Greeks, " + describe(chain[index]));
    }
}

void test_no_early_exercise_means_the_european_price() {
    BoundaryPricer pricer(alo_boundary({5, 2, 8, 15}, true));
    int tested = 0;
    for (Contract contract : list("random")) {
        (contract.type == OptionType::put ? contract.input.rate : contract.input.dividend_yield) =
            0.0;
        contract.input.dividend_yield = std::max(contract.input.dividend_yield, 0.0);
        contract.input.rate = std::max(contract.input.rate, 0.0);
        const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
        const double expected =
            dp::black_scholes(contract.type, {spot, strike, maturity, rate, yield, volatility})
                .price;
        expect_near(greeks(pricer, contract).price, expected, 1e-12 * spot, describe(contract));
        ++tested;
    }
    expect_true(tested > 500, "enough contracts");
}

// With enough iterations, ALO finds the same boundary from both starts.
void test_alo_from_the_shared_curve() {
    const AloSettings settings{8, 10, 8, 15};
    BoundaryPricer first_guess(alo_boundary(settings, true));
    BoundaryPricer shared_curve(alo_boundary(settings, true, Start::shared_curve));
    for (const std::string name : {"random", "near_boundary"}) {
        for (const Contract& contract : list(name)) {
            expect_near(greeks(shared_curve, contract).price, greeks(first_guess, contract).price,
                        1e-6 * unit(contract), describe(contract));
        }
    }
    expect_throws<std::invalid_argument>(
        [&] { (void)alo_boundary(settings, false, Start::shared_curve); },
        "the shared curve in double precision");
    expect_throws<std::invalid_argument>([&] { (void)alo_boundary(settings, true, Start::expiry); },
                                         "ALO from a boundary that is right only at expiry");
}

void test_the_tables() {
    expect_true(dp::fast::boundary_table_bytes({30, 15, 12}) == 2U * 30U * 15U * 12U * 64U,
                "size of a table");
    BoundaryPricer first_guess(dp::fast::boundary_table({30, 15, 12}));
    BoundaryPricer others[]{
        BoundaryPricer(dp::fast::boundary_table({40, 20, 16}, Start::expiry)),
        BoundaryPricer(dp::fast::boundary_table({40, 20, 16}, Start::shared_curve))};
    AloPricer labels(label_setting);
    for (const auto& [name, limit] : {std::pair{"random", 1e-6}, {"near_boundary", 2e-6}}) {
        const std::vector<Contract>& contracts = list(name);
        std::vector<double> expected(contracts.size());
        labels.price(contracts, expected.data());
        const auto check = [&](BoundaryPricer& pricer, const double most, const std::string& kind) {
            std::vector<double> actual(contracts.size());
            pricer.price(contracts, actual.data());
            double squares = 0.0;
            for (std::size_t index = 0; index < contracts.size(); ++index) {
                squares += std::pow((actual[index] - expected[index]) / unit(contracts[index]), 2);
            }
            expect_near(std::sqrt(squares / static_cast<double>(contracts.size())), 0.0, most,
                        kind + ", " + name);
        };
        check(first_guess, limit, "from the first guess");
        check(others[0], 2.0 * limit, "from the value at expiry");
        check(others[1], 2.0 * limit, "from the shared curve");
    }
    for (const auto& [start, label] : starts) {
        expect_throws<std::invalid_argument>(
            [&] { (void)dp::fast::boundary_table({30, 3, 12}, start); },
            "a table with too few points, " + label);
        // Whatever the input, no entry outside the table is read.
        const auto table = dp::fast::boundary_table({4, 4, 4}, start);
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        constexpr double infinity = std::numeric_limits<double>::infinity();
        for (const double rate : {0.0, 1e300, infinity, nan}) {
            for (const double yield : {-1e300, 0.0, infinity, nan}) {
                std::array<double, 16> gaps{};
                table->find(dp::fast::scaled(rate, yield, 0.2), gaps.data());
            }
        }
    }
}

// Here the boundary is 90 standard deviations from the strike, and the spot only 36. Whoever
// exercises now loses 0.3% of the spot.
void test_a_table_finds_a_boundary_far_from_the_strike() {
    const Contract contract{OptionType::call, {130.82, 68.567, 0.1312, 0.076741, 0.015086, 0.05}};
    const auto& [spot, strike, maturity, rate, yield, volatility] = contract.input;
    const double held =
        dp::black_scholes(contract.type, {spot, strike, maturity, rate, yield, volatility}).price;
    expect_true(held > spot - strike + 0.003 * spot, "exercising now loses money");
    for (const auto& [start, label] : starts) {
        BoundaryPricer pricer(dp::fast::boundary_table({8, 8, 8}, start));
        expect_near(greeks(pricer, contract).price, held, 1e-9 * spot, label);
    }
}

// The shared curve at the times of the price integral.
std::array<double, 16> shared_curve(const double rate, const double yield, const double deviation) {
    using dp::fast::Vs;
    const dp::fast::SharedCurve curve(dp::fast::scaled(rate, yield, deviation), false);
    alignas(64) std::array<float, 16> roots;
    alignas(64) std::array<float, 16> gaps;
    std::copy_n(dp::fast::price_rule<15>.left.begin(), roots.size(), roots.begin());
    for (std::size_t first = 0; first < roots.size(); first += dp::fast::elements<Vs>) {
        const Vs left = dp::fast::load_vector<Vs>(&roots[first]);
        dp::fast::store_vector<Vs>(
            &gaps[first], curve.gaps(left, dp::fast::reciprocal(left), dp::fast::logarithm(left)));
    }
    std::array<double, 16> result{};
    std::copy(gaps.begin(), gaps.end(), result.begin());
    return result;
}

// python/tests/ml/american_network_models.py wrote the file, for puts that together need every part
// of the curve.
void test_the_shared_curve_is_that_of_python() {
    std::ifstream file(std::string(DP_FAST_MODELS) + "/../shared_curve.csv");
    std::string line;
    std::getline(file, line);
    int puts = 0;
    for (; std::getline(file, line); ++puts) {
        std::istringstream cells(line);
        const auto next = [&] {
            std::string cell;
            std::getline(cells, cell, ',');
            return std::stod(cell);
        };
        const double rate = next();
        const double yield = next();
        for (const double actual : shared_curve(rate, yield, next())) {
            const double expected = next();
            expect_near(actual, expected, 2e-5 * (1.0 + expected), line.substr(0, 40));
        }
    }
    expect_true(puts > 20, "all puts of the file");
}

// A network corrects this curve. So it may be off by a little, but it must not jump.
void test_the_shared_curve() {
    const auto labels = alo_boundary({16, 10, 16, 15}, false);
    for (const double deviation : {0.02, 0.1, 0.4, 1.3}) {
        for (const double rate_per_deviation : {0.01, 0.1, 0.5}) {
            const double rate = std::min(rate_per_deviation * deviation, 0.24);
            for (const double share : {-0.2, 0.0, 0.3, 1.0, 1.2, 5.0}) {
                const double yield = std::min(share * rate, 0.24);
                const std::string label = "rate " + std::to_string(rate) + ", yield " +
                                          std::to_string(yield) + ", deviation " +
                                          std::to_string(deviation);
                std::array<double, 16> expected{};
                labels->find(dp::fast::scaled(rate, yield, deviation), expected.data());
                const auto actual = shared_curve(rate, yield, deviation);
                const auto moved = shared_curve(rate, yield + 1e-6 * rate, deviation);
                for (std::size_t moment = 0; moment < actual.size(); ++moment) {
                    expect_near(actual[moment], expected[moment], 0.25, label);
                    expect_near(moved[moment], actual[moment], 2e-3, "a jump, " + label);
                }
            }
        }
    }
    for (const auto& [rate, yield] : {std::pair{0.0, -0.03},
                                      {1e-12, 0.24},
                                      {1e-9, 0.0},
                                      {1e-13, 1.6e-12},
                                      {1e-15, 3e-9},
                                      {1e-12, 3e-12}}) {
        for (const double deviation : {0.003, 0.05, 0.3, 1.3}) {
            for (const double gap : shared_curve(rate, yield, deviation)) {
                expect_true(std::isfinite(gap) && gap > 0.0, "almost no interest");
            }
        }
    }
}

void test_bad_input_is_rejected() {
    const auto throws = [](const auto& action, const std::string& message) {
        expect_throws<std::invalid_argument>(action, message);
    };
    throws([] { (void)alo_boundary({9, 2, 8, 15}, true); }, "9 nodes");
    throws([] { (void)alo_boundary({5, -1, 8, 15}, true); }, "-1 iterations");
    throws([] { (void)alo_boundary({5, 2, 5, 15}, true); }, "5 boundary points");
    throws([] { (void)alo_boundary({5, 2, 8, 16}, true); }, "16 price points");
    throws([] { BoundaryPricer pricer(nullptr); }, "no source");
    const auto with_reach = [](const double reach) {
        BoundaryPricer pricer(alo_boundary({5, 2, 8, 15}, true), reach);
    };
    throws([&] { with_reach(-0.1); }, "a negative reach");
    throws([&] { with_reach(std::numeric_limits<double>::quiet_NaN()); },
           "a reach that is not a number");
    // A source says how many price points it is for, so the pricer cannot assume another number.
    for (const int points : {7, 15, 23, 31}) {
        expect_true(alo_boundary({5, 2, 8, points}, true)->points() == points, "price points");
    }
    expect_true(dp::fast::boundary_table({4, 4, 4})->points() == 15, "price points of a table");
    throws([] { BoundaryPricer pricer(std::make_shared<CountingSource>(14)); }, "14 price points");

    BoundaryPricer pricer(alo_boundary({5, 2, 8, 15}, true));
    const Contract good{OptionType::put, {100.0, 100.0, 1.0, 0.05, 0.02, 0.2}};
    const auto price = [&](const auto& change) {
        Contract contract = good;
        change(contract);
        double result = 0.0;
        pricer.price({&contract, 1U}, &result);
        return result;
    };
    expect_true(price([](Contract&) {}) > 5.0, "a good contract");
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    throws([&] { price([](Contract& each) { each.input.spot = 0.0; }); }, "no spot");
    throws([&] { price([](Contract& each) { each.input.strike = -1.0; }); }, "a negative strike");
    throws([&] { price([](Contract& each) { each.input.maturity = nan; }); }, "a missing maturity");
    throws([&] { price([](Contract& each) { each.input.volatility = 0.0; }); }, "no volatility");
    // Two exercise boundaries, which no method here can handle.
    throws(
        [&] {
            price([](Contract& each) {
                each.input.rate = -0.01;
                each.input.dividend_yield = -0.03;
            });
        },
        "two boundaries");
}

void test_quick_functions() {
    const auto first = [](const Vd value) { return value[0]; };
    for (double x = -700.0; x <= 700.0; x += 0.37) {
        const double expected = std::exp(x);
        expect_near(first(dp::fast::quick_exponential(dp::fast::constant<Vd>(x))) / expected, 1.0,
                    1.5e-12, "exp of " + std::to_string(x));
    }
    for (double x = -45.0; x <= 45.0; x += 0.0137) {
        const auto [cdf, pdf] = dp::fast::quick_normal(dp::fast::constant<Vd>(x));
        expect_near(first(cdf), 0.5 * std::erfc(-x / std::sqrt(2.0)), 3e-12,
                    "normal distribution at " + std::to_string(x));
        expect_near(first(pdf), std::exp(-0.5 * x * x) * 0.39894228040143267794, 1e-12,
                    "normal density at " + std::to_string(x));
        if (x != 0.0) {
            expect_near(first(dp::fast::quick_reciprocal(dp::fast::constant<Vd>(x))) * x, 1.0,
                        1e-12, "1 / " + std::to_string(x));
        }
    }
}

// Examples of the standard, FIPS 180-4, and lengths around the size of a block.
void test_sha256() {
    const auto check = [](const std::string& text, const std::string& expected) {
        expect_true(dp::fast::sha256(text) == expected,
                    "the digest of " + std::to_string(text.size()) + " bytes");
    };
    check("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    check(std::string(1'000'000, 'a'),
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    check(std::string(55, 'a'), "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    check(std::string(56, 'a'), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
    check(std::string(64, 'a'), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
}

}  // namespace

int main() {
    return run_tests({
        {"the formula is that of ALO", test_the_formula_is_that_of_alo},
        {"single precision is enough for a boundary",
         test_single_precision_is_enough_for_a_boundary},
        {"the formula is accurate enough", test_the_formula_is_accurate_enough},
        {"the chosen network is accurate enough", test_the_chosen_network_is_accurate_enough},
        {"the known error is removed", test_the_known_error_is_removed},
        {"a boundary is kept within one call only", test_a_boundary_is_kept_within_one_call_only},
        {"no early exercise means the European price",
         test_no_early_exercise_means_the_european_price},
        {"ALO from the shared curve", test_alo_from_the_shared_curve},
        {"the tables", test_the_tables},
        {"a table finds a boundary far from the strike",
         test_a_table_finds_a_boundary_far_from_the_strike},
        {"the shared curve is that of Python", test_the_shared_curve_is_that_of_python},
        {"the shared curve", test_the_shared_curve},
        {"bad input is rejected", test_bad_input_is_rejected},
        {"quick functions", test_quick_functions},
        {"SHA-256", test_sha256},
    });
}
