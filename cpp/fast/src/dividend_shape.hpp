#pragma once

#include <array>
#include <cstddef>

#include "jet.hpp"

// The shape of the exercise boundary of a put before an ex-date.
//
// Shortly before an ex-date, nobody exercises, because the dividend is worth more than the interest
// until then. Earlier than that, the boundary rises steeply. Seen in the right units, it rises in
// the same way for all options. This is that curve.
//
// Take a dividend D on a stock whose boundary right after the ex-date is L, both relative to the
// strike. Exercise starts to pay delta = ln(1 + D) / rate before the ex-date. With a borrow cost q,
// let kappa = q L / (rate - q L), delta' = delta (1 + kappa), eps = volatility * sqrt(delta'), and
// a = kappa * eps. At a time theta * delta' before the ex-date, the log of the boundary is about
//
//     ln(L + D) + eps * b + ln(1 + eps * t) - eps * t,    t = min(0, 1 / a - 1 / (a theta)).
//
// Here b(theta) solves 0 = 1 - theta (1 - a b) + theta H2(b / sqrt(theta))
//                          - a / 3 * theta^(3/2) H3(b / sqrt(theta))
//                          + integral over s < theta of (1 - a b) Phi(d) + a sqrt(theta - s) phi(d)
// with d = (b(s) - b(theta)) / sqrt(theta - s) and H_n(x) = E[max(Z + x, 0)^n] for a normal Z. In
// words: what waiting costs until the ex-date equals what it gains if the stock rises.
//
// As a function of b, zeta = theta (1 - a b) - 1 hardly changes with a. So one curve is enough. It
// is stored over the place p = ln(1 + zeta / 0.02) + 0.6 b, because points that are spread evenly
// in p suit the integrals of the pricer. tests/test_dividend_curves.cpp compares the curve with its
// equation.
namespace dp::fast::shape {

inline constexpr float zeta_scale = 0.02F;
inline constexpr float share_of_b = 0.6F;
// Below this place, zeta is zero and b is p / 0.6.
inline constexpr float first = -3.3F;
inline constexpr float last = 11.12F;
inline constexpr float per_piece = 32.0F / (last - first);

// b as a polynomial of fourth order on each of 32 pieces. Its value, slope, and curvature join
// where two pieces meet. A jump of the curvature would disturb the points of the integrals, which
// rely on smooth functions.
alignas(64) inline constexpr std::array<std::array<float, 32>, 5> pieces{{
    {-5.50000143e+00F, -4.74895954e+00F, -3.99817944e+00F, -3.25327301e+00F, -2.57292914e+00F,
     -2.08950877e+00F, -1.77436566e+00F, -1.54162586e+00F, -1.35031748e+00F, -1.18304312e+00F,
     -1.03193247e+00F, -8.93414855e-01F, -7.66124785e-01F, -6.49864852e-01F, -5.45012712e-01F,
     -4.52038586e-01F, -3.71197790e-01F, -3.02302033e-01F, -2.44634211e-01F, -1.97079077e-01F,
     -1.58298075e-01F, -1.26913205e-01F, -1.01637200e-01F, -8.13402906e-02F, -6.50689751e-02F,
     -5.20372950e-02F, -4.16061617e-02F, -3.32597457e-02F, -2.65832990e-02F, -2.12439951e-02F,
     -1.69749837e-02F, -1.35624241e-02F},
    {7.51077116e-01F, 7.51006424e-01F, 7.50101268e-01F, 7.32700825e-01F, 5.96753776e-01F,
     3.81186157e-01F, 2.63883978e-01F, 2.07869932e-01F, 1.77450582e-01F, 1.58342808e-01F,
     1.44450426e-01F, 1.32799208e-01F, 1.21806331e-01F, 1.10641137e-01F, 9.89938825e-02F,
     8.69129971e-02F, 7.47870952e-02F, 6.31251037e-02F, 5.24003655e-02F, 4.29361574e-02F,
     3.48575190e-02F, 2.81276926e-02F, 2.26128027e-02F, 1.81397479e-02F, 1.45335533e-02F,
     1.16359713e-02F, 9.31194890e-03F, 7.44974194e-03F, 5.95840067e-03F, 4.76450287e-03F,
     3.80901108e-03F, 3.04453284e-03F},
    {-1.66862257e-04F, -1.70144704e-04F, -1.52666040e-03F, -2.25580260e-02F, -1.16258778e-01F,
     -8.29610154e-02F, -3.86091247e-02F, -1.97862461e-02F, -1.16749052e-02F, -7.94038177e-03F,
     -6.22476358e-03F, -5.58171421e-03F, -5.50556974e-03F, -5.72253577e-03F, -5.93060954e-03F,
     -6.05461281e-03F, -5.99911902e-03F, -5.63695794e-03F, -5.06750960e-03F, -4.38872213e-03F,
     -3.69374338e-03F, -3.04734521e-03F, -2.48185568e-03F, -2.00564484e-03F, -1.61364791e-03F,
     -1.29514537e-03F, -1.03817985e-03F, -8.31614947e-04F, -6.65863685e-04F, -5.32980135e-04F,
     -4.26502345e-04F, -3.41232633e-04F},
    {2.65218201e-04F,  3.39470484e-04F, -3.26210429e-04F, -2.83638332e-02F, -5.24856150e-03F,
     1.90519169e-02F,  8.65562912e-03F, 3.74557590e-03F,  1.75236096e-03F,  8.44631111e-04F,
     3.69616871e-04F,  1.19780263e-04F, -9.41169219e-06F, -6.34647004e-05F, -1.36994218e-04F,
     -5.36750413e-05F, 9.48069719e-05F, 1.69546111e-04F,  2.18283021e-04F,  2.35488013e-04F,
     2.26727774e-04F,  2.02807845e-04F, 1.73183755e-04F,  1.43763027e-04F,  1.17379313e-04F,
     9.49575260e-05F,  7.64432407e-05F, 6.13874799e-05F,  4.92405889e-05F,  3.94833114e-05F,
     3.16798505e-05F,  2.55769392e-05F},
    {-1.33156180e-04F, -3.95821204e-04F, -3.34212231e-03F, -1.43487507e-03F, 8.17390811e-03F,
     -2.13397620e-03F, -1.19066832e-03F, -5.20897855e-04F, -2.53759936e-04F, -1.36379109e-04F,
     -7.76335291e-05F, -4.71993662e-05F, -3.14552017e-05F, -2.94663823e-06F, 4.78299153e-05F,
     3.60865051e-05F,  1.29566579e-05F,  1.01350561e-05F,  3.98967632e-06F,  -1.91417257e-06F,
     -5.63084541e-06F, -7.15569104e-06F, -7.22341292e-06F, -6.54867154e-06F, -5.60590979e-06F,
     -4.65116136e-06F, -3.79414223e-06F, -3.06852530e-06F, -2.47304047e-06F, -1.99535680e-06F,
     -1.62830656e-06F, -1.46495654e-06F},
}};

struct Point {
    Wide b;
    Wide slope;      // of b with p
    Wide curvature;  // the second derivative
};
[[nodiscard]] inline Point at(const Wide p) {
    const Wide place = (p - first) * per_piece;
    const Wide inside = minimum(maximum(place, Wide{}), all<Wide>(31.9999));
    const WideBits piece = whole(inside);
    const Wide x = inside - __builtin_convertvector(piece, Wide);
    const Wide one = look_up(pieces[1], piece);
    const Wide two = look_up(pieces[2], piece);
    const Wide three = look_up(pieces[3], piece);
    const Wide four = look_up(pieces[4], piece);
    const Wide b = look_up(pieces[0], piece) + x * (one + x * (two + x * (three + x * four)));
    const Wide slope =
        (one + x * (2.0F * two + x * (3.0F * three + x * (4.0F * four)))) * per_piece;
    const Wide curvature =
        (2.0F * two + x * (6.0F * three + x * (12.0F * four))) * (per_piece * per_piece);
    const Wide below = minimum(place, Wide{});
    return {b + below * (1.0F / (per_piece * share_of_b)),
            below < 0.0F ? all<Wide>(1.0 / share_of_b) : slope, below < 0.0F ? Wide{} : curvature};
}

// Where zeta has the logarithm v, to within 1e-3. This is a cubic on each of 32 pieces.
inline constexpr float lowest_log = -9.9034876F;
inline constexpr float highest_log = 7.1945281F;
inline constexpr float per_log_piece = 32.0F / (highest_log - lowest_log);

alignas(64) inline constexpr std::array<std::array<float, 32>, 4> place_cubics{{
    {-2.01343712e+00F, -1.92971495e+00F, -1.84585031e+00F, -1.75713186e+00F, -1.65943237e+00F,
     -1.55495422e+00F, -1.43785159e+00F, -1.30031619e+00F, -1.13577145e+00F, -9.30333602e-01F,
     -6.70894230e-01F, -3.44954393e-01F, 5.31000478e-02F,  5.19219666e-01F,  1.04088281e+00F,
     1.60153498e+00F,  2.18497910e+00F,  2.77791553e+00F,  3.37083304e+00F,  3.95798348e+00F,
     4.53681493e+00F,  5.10703702e+00F,  5.66956494e+00F,  6.22573474e+00F,  6.77686353e+00F,
     7.32407662e+00F,  7.86827590e+00F,  8.41016381e+00F,  8.95028087e+00F,  9.48904126e+00F,
     1.00267621e+01F,  1.05636863e+01F},
    {8.48108539e-02F, 8.30018334e-02F, 8.54686851e-02F, 9.24445961e-02F, 1.02654001e-01F,
     1.09263293e-01F, 1.26368880e-01F, 1.49595050e-01F, 1.82947157e-01F, 2.30097350e-01F,
     2.91344304e-01F, 3.61989599e-01F, 4.33673386e-01F, 4.96555505e-01F, 5.44051367e-01F,
     5.74579680e-01F, 5.90109731e-01F, 5.94174260e-01F, 5.90680982e-01F, 5.83173441e-01F,
     5.74432203e-01F, 5.66160158e-01F, 5.59114988e-01F, 5.53441734e-01F, 5.49001983e-01F,
     5.45573961e-01F, 5.42941717e-01F, 5.40924316e-01F, 5.39378887e-01F, 5.38194886e-01F,
     5.37287537e-01F, 5.36592213e-01F},
    {-1.45702003e-03F, 1.21568700e-04F,  2.77335780e-03F,  5.55530463e-03F,  -1.13686458e-03F,
     6.41242730e-03F,  1.02733793e-02F,  1.14969794e-02F,  2.03218760e-02F,  2.67791115e-02F,
     3.31413044e-02F,  3.65107405e-02F,  3.44565786e-02F,  2.78270563e-02F,  1.92740875e-02F,
     1.10632855e-02F,  4.41555715e-03F,  -2.76955421e-04F, -3.08409512e-03F, -4.28474044e-03F,
     -4.35828797e-03F, -3.85153711e-03F, -3.16231627e-03F, -2.49907540e-03F, -1.93867484e-03F,
     -1.49178518e-03F, -1.14402167e-03F, -8.76354491e-04F, -6.71493815e-04F, -5.14733587e-04F,
     -3.94650106e-04F, -3.03177781e-04F},
    {3.68339848e-04F,  7.41238114e-04F,  4.76398480e-04F,  -3.00401318e-04F, 2.96100679e-03F,
     1.42691087e-03F,  8.93137067e-04F,  3.45271627e-03F,  2.16881372e-03F,  2.56291011e-03F,
     1.45422864e-03F,  -4.45897902e-04F, -2.01034614e-03F, -2.71941693e-03F, -2.67328710e-03F,
     -2.19884012e-03F, -1.58886163e-03F, -9.79789080e-04F, -4.46450227e-04F, -5.72525265e-05F,
     1.48176944e-04F,  2.19301529e-04F,  2.17126335e-04F,  1.86133051e-04F,  1.49776103e-04F,
     1.17108523e-04F,  9.02141753e-05F,  6.90933525e-05F,  5.29956998e-05F,  4.07058928e-05F,
     3.13255708e-05F,  2.46846843e-05F},
}};
[[nodiscard]] inline Wide place_of(const Wide v) {
    const Wide place = (v - lowest_log) * per_log_piece;
    const Wide inside = minimum(maximum(place, Wide{}), all<Wide>(31.9999));
    const WideBits piece = whole(inside);
    const Wide x = inside - __builtin_convertvector(piece, Wide);
    return (look_up(place_cubics[0], piece) + x * look_up(place_cubics[1], piece)) +
           (x * x) * (look_up(place_cubics[2], piece) + x * look_up(place_cubics[3], piece));
}

// Where b has this value, to within 0.3.
[[nodiscard]] inline Wide roughly_where(const Wide b) {
    constexpr float straight = 3.6F;  // below minus this, the curve is a line
    const Wide v = quick_logarithm(minimum(maximum(-b, all<Wide>(0.0107)), all<Wide>(straight)));
    const Wide square = v * v;
    return ((v * -2.89603F + 1.22959F) + square * ((v * 0.1128F - 0.10026F) + square * 0.02336F)) +
           share_of_b * minimum(b + straight, Wide{});
}
// The same after one step of Newton's method.
[[nodiscard]] inline Wide where(const Wide b) {
    const Wide p = roughly_where(b);
    const Point there = at(p);
    return p - (there.b - b) * reciprocal(there.slope);
}

// With a borrow cost, the place where the start curve has come down by `depth`, in units of the
// deviation. That is where -b - zeta / tilt equals depth * (1 + zeta). One step of Newton's method
// is enough. If the place it finds is too high, hardly any time is left from there on.
[[nodiscard]] inline Wide where_down(const Wide tilt, const Wide depth) {
    const Wide both = 1.0F + tilt * depth;
    const Wide close = quick_logarithm(maximum(0.3F * tilt * reciprocal(both), all<Wide>(5e-5)));
    const Wide p = minimum(place_of(close), roughly_where(-depth));
    const auto [b, slope, curvature] = at(p);
    const Wide rise = safe_exponential(p - share_of_b * b) * zeta_scale;
    const Wide value = tilt * (b + depth) + both * (rise - zeta_scale);
    const Wide steepness = tilt * slope + both * rise * (1.0F - share_of_b * slope);
    const Wide step = value * reciprocal(maximum(steepness, all<Wide>(1e-12)));
    return p - minimum(maximum(step, all<Wide>(-0.5)), all<Wide>(0.5));
}

// The curve at the beginning of a period. Far below the boundary p - 0.6 b is almost zero, so the
// width of a period is a little larger than that.
inline constexpr float least_width = 0.05F;
template <class V>
struct Reach {
    V p;
    V b;
    V slope;  // of b with p
    V width;  // p - 0.6 b + 0.05
    V rise;   // zeta + 0.02
};
// The place at which (1 + zeta) / (1 - tilt * b) is `share`, the length of the period in units of
// delta'. This is one step of Newton's method from p.
template <class T>
[[nodiscard]] inline Reach<T> reach(const T& share, const T& tilt, const Wide p) {
    const auto [b, slope, curvature] = at(p);
    const Wide rise = safe_exponential(p - share_of_b * b) * zeta_scale;
    const Wide per_place = 1.0F - share_of_b * slope;
    const Wide change = rise * per_place + jet::value(share) * jet::value(tilt) * slope;
    const T step = (share * (1.0F - tilt * b) - (rise + (1.0F - zeta_scale))) *
                   reciprocal(maximum(change, all<Wide>(1e-12)));
    return {T(step + p), T(step * slope + b), T(step * curvature + slope),
            T(step * per_place + (p - share_of_b * b + least_width)),
            T(step * (rise * per_place) + rise)};
}
// A better place for the equation with a borrow cost, by one step of Halley's method.
[[nodiscard]] inline Wide closer(const Wide share, const Wide tilt, const Wide p) {
    const auto [b, slope, curvature] = at(p);
    const Wide rise = safe_exponential(p - share_of_b * b) * zeta_scale;
    const Wide per_place = 1.0F - share_of_b * slope;
    const Wide lean = share * tilt;
    const Wide value = (rise + (1.0F - zeta_scale)) - (share - lean * b);
    const Wide first_ = rise * per_place + lean * slope;
    const Wide second = rise * (per_place * per_place - share_of_b * curvature) + lean * curvature;
    const Wide square = first_ * first_;
    return p - 2.0F * value * first_ *
                   reciprocal(maximum(2.0F * square - value * second, square + 1e-24F));
}
// `reach` without a borrow cost, for which the tilt is zero.
template <class T>
[[nodiscard]] inline Reach<T> reach(const T& share, const Wide p) {
    const auto [b, slope, curvature] = at(p);
    const Wide rise = safe_exponential(p - share_of_b * b) * zeta_scale;
    const Wide per_place = 1.0F - share_of_b * slope;
    const T step = (share - (rise + (1.0F - zeta_scale))) *
                   reciprocal(maximum(rise * per_place, all<Wide>(1e-12)));
    return {T(step + p), T(step * slope + b), T(step * curvature + slope),
            T(step * per_place + (p - share_of_b * b + least_width)),
            T(step * (rise * per_place) + rise)};
}

}  // namespace dp::fast::shape
