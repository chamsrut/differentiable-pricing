#include "check.hpp"
#include "dp/fast/math.hpp"

namespace {

void test_elementary_functions() {
    double worst_exp = 0.0;
    double worst_log = 0.0;
    double worst_cdf = 0.0;
    double worst_pdf = 0.0;
    for (int index = -40000; index <= 40000; ++index) {
        const double x = index * 1e-3 + 1e-5;
        worst_exp = std::max(worst_exp, std::abs(dp::fast::exponential(x) / std::exp(x) - 1.0));
        worst_log = std::max(
            worst_log, std::abs(dp::fast::logarithm(std::exp(x)) - x) / std::max(1.0, std::abs(x)));
        const auto [cdf, pdf] = dp::fast::normal(x);
        if (std::abs(x) < 37.0) {
            worst_cdf = std::max(worst_cdf, std::abs(cdf - 0.5 * std::erfc(-x / std::sqrt(2.0))));
            const double expected = std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::acos(-1.0));
            worst_pdf = std::max(worst_pdf, std::abs(pdf - expected));
        }
    }
    expect_true(worst_exp < 1e-15, "exp is accurate");
    expect_true(worst_log < 1e-15, "log is accurate");
    expect_true(worst_cdf < 1e-15, "the normal distribution is accurate");
    expect_true(worst_pdf < 1e-15, "the normal density is accurate");

    // A vector of numbers gives the same results as the numbers one by one: to the last bit in the
    // portable build, and to rounding where the compiler may fuse operations.
    dp::fast::Vd input;
    for (int lane = 0; lane < dp::fast::lanes; ++lane) {
        input[lane] = 0.7 * lane - 2.3;
    }
    const double tolerance = dp::fast::portable ? 0.0 : 1e-14;
    const dp::fast::Vd exps = dp::fast::exponential(input);
    const dp::fast::Vd logs = dp::fast::logarithm(exps);
    const dp::fast::Vd cdfs = dp::fast::normal(input).cdf;
    for (int lane = 0; lane < dp::fast::lanes; ++lane) {
        expect_near(exps[lane], dp::fast::exponential(input[lane]), tolerance, "vector exp");
        expect_near(logs[lane], dp::fast::logarithm(exps[lane]), tolerance, "vector log");
        expect_near(cdfs[lane], dp::fast::normal(input[lane]).cdf, tolerance, "vector normal");
    }
}

void test_quadrature() {
    for (const int count : {1, 2, 7, 16, 33, 128, 512}) {
        const auto rule = dp::fast::gauss_legendre(count);
        double total = 0.0;
        double fourth = 0.0;
        double wave = 0.0;
        for (std::size_t index = 0; index < rule.nodes.size(); ++index) {
            const double x = rule.nodes[index];
            total += rule.weights[index];
            fourth += rule.weights[index] * x * x * x * x;
            wave += rule.weights[index] * std::cos(3.0 * x);
        }
        expect_near(total, 2.0, 1e-13, "weights sum to the length of the interval");
        if (count >= 3) {
            expect_near(fourth, 0.4, 1e-13, "a fourth power is integrated exactly");
        }
        if (count >= 16) {
            expect_near(wave, 2.0 * std::sin(3.0) / 3.0, 1e-13, "a cosine is integrated");
        }
    }
    for (int index = 0; index <= 100; ++index) {
        const double angle = index * std::acos(-1.0) / 200.0;
        expect_near(dp::fast::sine(angle), std::sin(angle), 1e-15, "sine");
        expect_near(dp::fast::cosine(angle), std::cos(angle), 1e-15, "cosine");
    }
}

}  // namespace

int main() {
    return run_tests({
        {"elementary functions", test_elementary_functions},
        {"quadrature", test_quadrature},
    });
}
