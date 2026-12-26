#pragma once

#include "dp/fast/math.hpp"
#include "dp/fast/simd.hpp"

// exp and the normal distribution in double precision, with errors of about 1e-12 instead of 1e-16.
//
// The price formula of dp/fast/boundary.hpp uses them. Its boundaries cause errors of 1e-8 or more,
// so the last four digits of math.hpp would be wasted time there. As in single.hpp, the polynomials
// are split into parts that run side by side.
namespace dp::fast {

[[nodiscard]] inline Vd quick_reciprocal(const Vd value) {
#if defined(DP_FAST_AVX512)
    // A fast first estimate, with an error of 6e-5, and one step that leaves its third power.
    const Vd estimate = std::bit_cast<Vd>(_mm512_rcp14_pd(std::bit_cast<__m512d>(value)));
    const Vd error = 1.0 - value * estimate;
    return estimate + estimate * (error + error * error);
#else
    return 1.0 / value;
#endif
}

// exp(x) for x between -700 and 700, which it does not check. The relative error is below 1e-12.
[[nodiscard]] inline Vd quick_exponential(const Vd x) {
    const Vd shifted = x * 1.4426950408889634074 + detail::shifter;
    const Vd count = shifted - detail::shifter;
    const Vd r = x - count * 0.69314718055994530942;
    const Vd r2 = r * r;
    // A polynomial with the smallest largest error on |r| <= ln(2) / 2.
    const Vd low = (r * 0.166666668855771 + 0.5000000000618846) * r2 +
                   (r * 0.999999999980608 + 0.9999999999997621);
    const Vd high =
        ((r * 2.472716048931173e-05 + 0.0001991543663766631) * r + 0.0013889178848426563) * r2 +
        (r * 0.00833326700577949 + 0.04166666421800063);
    return (high * (r2 * r2) + low) * from_bits((bits(shifted) << 52) + (std::int64_t{1023} << 52));
}

// Standard normal distribution and density, with an absolute error below 3e-12.
[[nodiscard]] inline Normal<Vd> quick_normal(const Vd x) {
    const Vd a = minimum(maximum(x, Vd{} - x), constant<Vd>(37.0));
    const Vd e = quick_exponential(a * a * -0.5);
    // The tail is the density times t * P(t), with t = 1 / (1 + 0.24 a) and the polynomial P that
    // has the smallest largest error.
    const Vd t = quick_reciprocal(a * 0.24 + 1.0);
    const Vd t2 = t * t;
    const Vd low = (t * -0.22965779067752667 + 0.18642765640929448) * t2 +
                   (t * 0.07845260441670156 + 0.09711822679164553);
    const Vd high =
        ((t * 0.04444173672242853 - 0.28975776187580116) * t + 0.6978206670765394) * t2 +
        (t * -0.7748472499346694 + 0.6900019110736877);
    const Vd tail = e * t * (high * (t2 * t2) + low);
    return {x > Vd{} ? 1.0 - tail : tail, e * 0.39894228040143267794};
}

}  // namespace dp::fast
