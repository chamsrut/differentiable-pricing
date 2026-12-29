// The vectors of sixteen floats, their functions, and the numbers that carry derivatives.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../src/jet.hpp"
#include "../src/wide.hpp"
#include "../src/wide_math.hpp"
#include "check.hpp"

namespace {

using dp::fast::all_places;
using dp::fast::Jet;
using dp::fast::Wide;
using dp::fast::wide;
using dp::fast::WideBits;

[[nodiscard]] double normal_cdf(const double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
[[nodiscard]] double normal_pdf(const double x) {
    return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::acos(-1.0));
}

// The largest error of a function between two ends, in units of `scale`.
template <class Function, class Exact, class Scale>
[[nodiscard]] double worst(const double low, const double high, const Function& function,
                           const Exact& exact, const Scale& scale) {
    constexpr int vectors = 20'000;
    double result = 0.0;
    for (int index = 0; index < vectors; ++index) {
        Wide x;
        for (std::size_t place = 0; place < wide; ++place) {
            const double share =
                (index + static_cast<double>(place) / static_cast<double>(wide)) / vectors;
            x[place] = static_cast<float>(low + (high - low) * share);
        }
        const Wide y = function(x);
        for (std::size_t place = 0; place < wide; ++place) {
            const double at = x[place];
            const double error = std::abs(static_cast<double>(y[place]) - exact(at)) / scale(at);
            result = std::max(result, std::isfinite(error) ? error : 1e30);
        }
    }
    return result;
}

void functions_are_accurate() {
    const auto exp = [](const double x) { return std::exp(x); };
    const auto log = [](const double x) { return std::log(x); };
    const auto root = [](const double x) { return std::sqrt(x); };
    const auto one = [](double) { return 1.0; };
    expect_near(worst(
                    -87.0, 88.0, [](const Wide x) { return dp::fast::quick_exponential(x); }, exp,
                    [&](const double x) { return exp(x) * (1.0 + std::abs(x) / 10.0); }),
                0.0, 3e-7, "exp");
    for (const auto& [low, high] :
         {std::array{1e-30, 1e-20}, std::array{1e-4, 0.5}, std::array{0.5, 2.0},
          std::array{2.0, 1e4}, std::array{1e20, 1e30}}) {
        expect_near(worst(
                        low, high, [](const Wide x) { return dp::fast::quick_logarithm(x); }, log,
                        [&](const double x) { return 1.0 + std::abs(log(x)); }),
                    0.0, 3e-7, "ln");
    }
    expect_near(
        worst(
            -20.0, 20.0, [](const Wide x) { return dp::fast::cumulative(x); }, normal_cdf, one),
        0.0, 4e-7, "the normal distribution from a table");
    expect_near(worst(
                    -20.0, 20.0, [](const Wide x) { return dp::fast::quick_normal(x).cdf; },
                    normal_cdf, one),
                0.0, 4e-7, "the normal distribution");
    expect_near(worst(
                    -20.0, 20.0, [](const Wide x) { return dp::fast::quick_normal(x).pdf; },
                    normal_pdf, one),
                0.0, 2e-7, "the normal density");
    expect_near(
        worst(
            -20.0, 20.0, [](const Wide x) { return dp::fast::density(x); }, normal_pdf, one),
        0.0, 2e-7, "the normal density alone");
    const auto per = [](const double x) { return 1.0 / x; };
    const auto per_root = [](const double x) { return 1.0 / std::sqrt(x); };
    expect_near(worst(
                    1e-6, 1e6, [](const Wide x) { return dp::fast::square_root(x); }, root, root),
                0.0, 2e-7, "square root");
    expect_near(worst(
                    1e-6, 1e6, [](const Wide x) { return dp::fast::reciprocal(x); }, per, per),
                0.0, 2e-7, "reciprocal");
    expect_near(worst(
                    1e-6, 1e6, [](const Wide x) { return dp::fast::reciprocal_root(x); }, per_root,
                    per_root),
                0.0, 2e-7, "reciprocal of a square root");
}

void extreme_numbers_stay_finite() {
    const Wide x{-1e18F, -1000.0F, -88.0F, -51.0F, 81.0F, 1000.0F, 1e18F, 0.0F};
    const Wide limited = dp::fast::safe_exponential(x);
    const Wide falling = dp::fast::falling_exponential(dp::fast::minimum(x, Wide{}));
    const Wide chance = dp::fast::cumulative(x);
    const auto at = dp::fast::quick_normal(x);
    for (std::size_t place = 0; place < 8U; ++place) {
        const double exact = normal_cdf(x[place]);
        expect_true(limited[place] > 1.9e-22F && limited[place] < 5.6e34F, "limited exponential");
        expect_near(falling[place], std::exp(std::min(0.0F, x[place])), 1e-20,
                    "falling exponential");
        expect_near(chance[place], exact, 4e-7, "chance far away");
        expect_near(at.cdf[place], exact, 4e-7, "chance far away, with density");
        expect_true(at.pdf[place] >= 0.0F && at.pdf[place] < 0.4F, "density far away");
    }
}

// Every way to move numbers, against the same with one number at a time.
void numbers_move_to_the_right_places() {
    Wide x;
    Wide y;
    WideBits from;
    alignas(64) std::array<float, 32> table;
    for (std::size_t place = 0; place < wide; ++place) {
        x[place] = static_cast<float>(3U * place + 1U);
        y[place] = -static_cast<float>(5U * place + 2U);
        from[place] = static_cast<std::int32_t>((7U * place + 18U) % 32U);
        table[place] = static_cast<float>(place) * 0.5F;
        table[place + wide] = static_cast<float>(place) * -0.25F;
    }
    const auto same = [](const Wide found, const auto& expected, const std::string& name) {
        for (std::size_t place = 0; place < wide; ++place) {
            expect_near(found[place], expected(place), 0.0, name);
        }
    };
    const auto source = [&](const std::size_t place) {
        return static_cast<std::size_t>(from[place]);
    };
    same(
        dp::fast::look_up(table, from), [&](const std::size_t p) { return table[source(p)]; },
        "table");
    same(
        dp::fast::take(x, y, from),
        [&](const std::size_t p) { return source(p) < wide ? x[source(p)] : y[source(p) - wide]; },
        "from two vectors");
    same(
        dp::fast::take(x, from & 15), [&](const std::size_t p) { return x[source(p) % wide]; },
        "from one vector");
    same(
        dp::fast::shifted(x, y), [&](const std::size_t p) { return p == 0U ? y[0] : x[p - 1U]; },
        "one place back");
    same(
        dp::fast::advanced(x), [&](const std::size_t p) { return x[std::min(p + 1U, wide - 1U)]; },
        "one place forward");
    for (std::size_t changed = 0; changed < wide; ++changed) {
        same(
            dp::fast::with(x, changed, 0.5F),
            [&](const std::size_t p) { return p == changed ? 0.5F : x[p]; }, "a new number");
        same(
            dp::fast::with(x, changed, y, 3U),
            [&](const std::size_t p) { return p == changed ? y[3] : x[p]; },
            "a number of another vector");
    }

    float before = 0.0F;
    const Wide sums = dp::fast::sums_before(x);
    for (std::size_t place = 0; place < wide; ++place) {
        expect_near(sums[place], before, 0.0, "sums before each place");
        before += x[place];
    }
    expect_near(dp::fast::sum(x), before, 0.0, "sum");
    std::array<Wide, 8> eight;
    for (std::size_t k = 0; k < eight.size(); ++k) {
        eight[k] = x * static_cast<float>(k + 1U);
    }
    same(
        dp::fast::sums_of_eight(eight),
        [&](const std::size_t p) { return before * static_cast<float>(p % 8U + 1U); },
        "sums of eight vectors");

    const WideBits third = all_places % 3 == 0;
    expect_true(dp::fast::bits_of(third) == 0b1001001001001001U, "bits of a comparison");
    same(
        dp::fast::only(third, x), [&](const std::size_t p) { return p % 3U == 0U ? x[p] : 0.0F; },
        "only some places");
    expect_true(dp::fast::whole(x * 0.4F)[2] == 2, "the integer below");
}

// --- Derivatives ---------------------------------------------------------------------------------

using Number = Jet<Wide, 2, 2>;
// Two derivatives in the spot, and one in each of the other inputs.
using Derivatives = std::array<double, 4>;

[[nodiscard]] Wide everywhere(const double x) { return Wide{} + static_cast<float>(x); }
[[nodiscard]] Number number(const double x, const Derivatives& by) {
    return {everywhere(x),
            {everywhere(by[0]), everywhere(by[1])},
            {everywhere(by[2]), everywhere(by[3])}};
}
void expect_number(const Number& found, const double value, const Derivatives& expected,
                   const std::string& name) {
    const auto near = [&](const Wide x, const double y) {
        expect_near(x[5], y, 2e-6 * (1.0 + std::abs(y)), name);
    };
    near(found.value, value);
    near(found.spot[0], expected[0]);
    near(found.spot[1], expected[1]);
    near(found.others[0], expected[2]);
    near(found.others[1], expected[3]);
}

struct Case {
    const char* name;
    Number (*function)(const Number&);
    std::array<double, 3> (*exact)(double);  // with the first two derivatives
};

void functions_follow_the_chain_rule() {
    const auto exp = [](const double x) {
        return std::array{std::exp(x), std::exp(x), std::exp(x)};
    };
    const std::vector<Case> cases{
        {"1 / x", [](const Number& x) { return dp::fast::reciprocal(x); },
         [](const double x) { return std::array{1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x)}; }},
        {"sqrt(x)", [](const Number& x) { return dp::fast::square_root(x); },
         [](const double x) {
             return std::array{std::sqrt(x), 0.5 / std::sqrt(x), -0.25 / (x * std::sqrt(x))};
         }},
        {"1 / sqrt(x)", [](const Number& x) { return dp::fast::reciprocal_root(x); },
         [](const double x) {
             const double f = 1.0 / std::sqrt(x);
             return std::array{f, -0.5 * f / x, 0.75 * f / (x * x)};
         }},
        {"exp(x)", [](const Number& x) { return dp::fast::quick_exponential(x); }, exp},
        {"exp(x) with a limit", [](const Number& x) { return dp::fast::falling_exponential(x); },
         exp},
        {"ln(x)", [](const Number& x) { return dp::fast::quick_logarithm(x); },
         [](const double x) { return std::array{std::log(x), 1.0 / x, -1.0 / (x * x)}; }},
        {"the normal distribution", [](const Number& x) { return dp::fast::cumulative(x); },
         [](const double x) {
             return std::array{normal_cdf(x), normal_pdf(x), -x * normal_pdf(x)};
         }},
        {"the normal density", [](const Number& x) { return dp::fast::density(x); },
         [](const double x) {
             return std::array{normal_pdf(x), -x * normal_pdf(x), (x * x - 1.0) * normal_pdf(x)};
         }},
    };
    const Derivatives by{0.7, -1.3, 0.2, -0.6};
    for (const auto& [name, function, exact] : cases) {
        for (const double x : {0.3, 1.0, 2.7}) {
            const auto [f, first, second] = exact(x);
            expect_number(function(number(x, by)), f,
                          {first * by[0], first * by[1] + second * by[0] * by[0], first * by[2],
                           first * by[3]},
                          name);
        }
    }
}

void operations_follow_the_product_rule() {
    const double a = 1.7;
    const double b = -0.4;
    const Derivatives x{0.7, -1.3, 0.2, -0.6};
    const Derivatives y{-0.5, 0.9, 1.1, 0.3};
    const Number left = number(a, x);
    const Number right = number(b, y);
    Derivatives sum{};
    Derivatives difference{};
    Derivatives product{};
    Derivatives scaled{};
    for (std::size_t k = 0; k < x.size(); ++k) {
        sum[k] = x[k] + y[k];
        difference[k] = x[k] - y[k];
        product[k] = x[k] * b + a * y[k] + (k == 1U ? 2.0 * x[0] * y[0] : 0.0);
        scaled[k] = 3.0 * x[k];
    }
    expect_number(left + right, a + b, sum, "sum");
    expect_number(left - right, a - b, difference, "difference");
    expect_number(left * right, a * b, product, "product");
    expect_number(3.0F * left, 3.0 * a, scaled, "product with a plain number");
    expect_number(left + 2.0F, a + 2.0, x, "sum with a plain number");

    // Numbers without some of the derivatives.
    const Derivatives with_rate{0.5 * x[0], 0.5 * x[1], 0.5 * x[2] + 2.0 * a, 0.5 * x[3]};
    const Jet<Wide, 0, 1> rated{everywhere(0.5), {}, {everywhere(2.0)}};
    const Jet<float, 0, 1> single{0.5F, {}, {2.0F}};
    expect_number(left * rated, 0.5 * a, with_rate, "product with a number that has fewer");
    expect_number(left * single, 0.5 * a, with_rate, "product with a single number");
    expect_number(dp::fast::as<Number>(rated), 0.5, {0.0, 0.0, 2.0, 0.0}, "more derivatives");

    expect_number(dp::fast::at_most(left, everywhere(2.0)), a, x, "below the limit");
    expect_number(dp::fast::at_most(left, everywhere(1.0)), 1.0, {}, "at the limit");
    expect_number(dp::fast::at_least(right, everywhere(-1.0)), b, y, "above the limit");
    expect_number(dp::fast::at_least(right, everywhere(1.0)), 1.0, {}, "at the lower limit");
}

void vectors_move_with_their_derivatives() {
    Jet<Wide, 0, 2> x{};
    for (std::size_t place = 0; place < wide; ++place) {
        x.value[place] = static_cast<float>(place);
        x.others[0][place] = static_cast<float>(2U * place);
        x.others[1][place] = 1.0F;
    }
    const auto total = dp::fast::total(x);
    expect_near(total.value, 120.0, 0.0, "sum of the values");
    expect_near(total.others[0], 240.0, 0.0, "sum of the first derivatives");
    expect_near(total.others[1], 16.0, 0.0, "sum of the second ones");
    expect_near(dp::fast::at_place(x, 9U).others[0], 18.0, 0.0, "one place");
    expect_near(dp::fast::take(x, 15 - all_places).others[0][1], 28.0, 0.0, "reversed");
    const auto changed = dp::fast::with(x, 4U, Jet<float, 0, 2>{7.0F, {}, {8.0F, 9.0F}});
    expect_near(changed.value[4], 7.0, 0.0, "a new value");
    expect_near(changed.others[1][4], 9.0, 0.0, "a new derivative");
    expect_near(changed.others[0][5], 10.0, 0.0, "the place behind it");
}

}  // namespace

int main() {
    return run_tests({
        {"functions_are_accurate", functions_are_accurate},
        {"extreme_numbers_stay_finite", extreme_numbers_stay_finite},
        {"numbers_move_to_the_right_places", numbers_move_to_the_right_places},
        {"functions_follow_the_chain_rule", functions_follow_the_chain_rule},
        {"operations_follow_the_product_rule", operations_follow_the_product_rule},
        {"vectors_move_with_their_derivatives", vectors_move_with_their_derivatives},
    });
}
