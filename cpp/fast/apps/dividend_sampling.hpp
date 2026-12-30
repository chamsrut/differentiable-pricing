#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dp/fast/dividend_put.hpp"
#include "dp/fast/math.hpp"
#include "dp/fast/simd.hpp"
#include "sampling.hpp"

// Random options on stocks with cash dividends (task 10C). As in sampling.hpp, a problem depends
// only on the seed, its partition, and its row number. The strike is always 1.

// The options that count. A range of the configuration.
struct DividendRange {
    Range volatility;
    Range maturity;
    double deviation;  // largest volatility times the root of the time to expiry
    Range rate;
    Range borrow_cost;      // relative to the rate
    std::size_t dividends;  // most of them before expiry
    Range dividend;         // each, relative to the strike
    double all_dividends;   // together, relative to the spot, at most this
    double zero_spot;       // and at most exp(-zero_spot * volatility * sqrt(maturity))
    // Relative to the interest on the strike since the ex-date before it, every dividend but the
    // first is at most `small`. Or every dividend is more than `large`, counted from today for the
    // first one. A `large` of zero stands for never.
    double small;
    double large;
    Range spot;
    // Whether `small` compares with the interest less the borrow cost of a stock that is worth the
    // strike. Early exercise earns no more than that.
    bool less_borrow_cost;
};

// How problems of one kind are drawn. Those outside the range are drawn again.
struct DividendStratum {
    double weight;
    Range rate;
    double no_borrow_cost;  // share of problems without one
    Range borrow_cost;      // of the others, relative to the rate
    Range volatility;       // its log is uniform
    Range maturity;         // its root is uniform
    double paid;            // share of problems with a first dividend before expiry, at least
    double dates_vary;      // the time between two dividends varies by up to this share
    double amounts_vary;    // and their size by up to this one
    bool of_interest;       // sizes are relative to the interest on the strike, or yearly yields
    Range dividend;         // the log of the size is uniform
    std::vector<double> intervals;  // between two dividends, in years, all equally likely
};

// No dividend is paid within this time from today or from expiry. For an option that expires on an
// ex-date, about this much is left when the market opens without the dividend.
inline constexpr double closest_date = 0.25 / 365.0;

// What the strike earns in some years, and what `small` compares a dividend with.
[[nodiscard]] inline double interest_of(const dp::fast::DividendProblem& problem,
                                        const double years) {
    return dp::fast::exponential(problem.rate * years) - 1.0;
}
[[nodiscard]] inline double earned(const DividendRange& range,
                                   const dp::fast::DividendProblem& problem, const double years) {
    const double cost =
        range.less_borrow_cost ? dp::fast::exponential(problem.yield * years) - 1.0 : 0.0;
    return interest_of(problem, years) - cost;
}

// Whether every dividend is small enough, or every one is large. In between, exercise pays only for
// a short time after some ex-dates.
[[nodiscard]] inline bool allowed_dividends(const DividendRange& range,
                                            const dp::fast::DividendProblem& problem) {
    bool small = true;
    bool large = range.large > 0.0;
    double before = 0.0;
    for (std::size_t index = 0; index < problem.dividends.size(); ++index) {
        const auto [date, amount] = problem.dividends[index];
        if (amount < range.dividend.low || amount > range.dividend.high) {
            return false;
        }
        const double years = date - before;
        small = small && (index == 0U || amount <= range.small * earned(range, problem, years));
        large = large && amount > range.large * interest_of(problem, years);
        before = date;
    }
    return problem.dividends.size() <= range.dividends && (small || large);
}

// The log of the lowest and the highest spot that count. Spots more than five standard deviations
// away are left out, because there a price is almost exactly zero or its exercise value.
[[nodiscard]] inline Range allowed_spots(const DividendRange& range,
                                         const dp::fast::DividendProblem& problem) {
    const double deviation = problem.volatility * dp::fast::square_root(problem.maturity);
    double paid = 0.0;
    for (const dp::CashDividend& dividend : problem.dividends) {
        paid += dividend.amount;
    }
    const double most =
        std::min(range.all_dividends, dp::fast::exponential(-range.zero_spot * deviation));
    return {std::max({dp::fast::logarithm(range.spot.low), -5.0 * deviation,
                      paid > 0.0 ? dp::fast::logarithm(paid / most) : -5.0 * deviation}),
            std::min(dp::fast::logarithm(range.spot.high),
                     dp::fast::logarithm(1.0 + paid) + 5.0 * deviation)};
}

[[nodiscard]] inline bool allowed(const DividendRange& range,
                                  const dp::fast::DividendProblem& problem) {
    const auto inside = [](const Range& limits, const double value) {
        return value >= limits.low && value <= limits.high;
    };
    const double deviation = problem.volatility * dp::fast::square_root(problem.maturity);
    const Range spots = allowed_spots(range, problem);
    return inside(range.volatility, problem.volatility) &&
           inside(range.maturity, problem.maturity) && deviation <= range.deviation &&
           inside(range.rate, problem.rate) &&
           inside(range.borrow_cost, problem.yield / problem.rate) &&
           allowed_dividends(range, problem) && spots.low < spots.high;
}

// The first ex-date, or expiry without dividends.
[[nodiscard]] inline double first_date(const dp::fast::DividendProblem& problem) {
    return problem.dividends.empty() ? problem.maturity : problem.dividends.front().ex_time;
}

// One more spot for a put that may be exercised today, 0 to 0.5 standard deviations above today's
// boundary. `log_boundary` is -infinity if nobody exercises. There is none outside the range.
[[nodiscard]] inline std::optional<double> spot_near_boundary(
    const DividendRange& range, const dp::fast::DividendProblem& problem, const double log_boundary,
    RowRandom random) {
    const double deviation = problem.volatility * dp::fast::square_root(problem.maturity);
    const double log_spot = log_boundary + random.between(0.0, 0.5) * deviation;
    const Range limits = allowed_spots(range, problem);
    if (log_spot > limits.low && log_spot < limits.high) {
        return dp::fast::exponential(log_spot);
    }
    return std::nullopt;
}
// Its random numbers are those of a partition that does not exist.
inline constexpr std::uint64_t near_boundary_partition = 1000;

struct DividendSample {
    dp::fast::DividendProblem problem;
    std::vector<double> spots;
    std::size_t stratum;
};

namespace dividend_sampling {

[[nodiscard]] inline double uniform(RowRandom& random, const Range& range) {
    return random.between(range.low, range.high);
}
[[nodiscard]] inline double log_uniform(RowRandom& random, const Range& range) {
    return dp::fast::exponential(
        random.between(dp::fast::logarithm(range.low), dp::fast::logarithm(range.high)));
}
template <class T>
[[nodiscard]] const T& one_of(RowRandom& random, const std::vector<T>& values) {
    return values[static_cast<std::size_t>(
        random.between(0.0, static_cast<double>(values.size())))];
}

[[nodiscard]] inline std::optional<dp::fast::DividendProblem> draw(const DividendStratum& stratum,
                                                                   const DividendRange& range,
                                                                   RowRandom& random) {
    dp::fast::DividendProblem problem{};
    problem.rate = uniform(random, stratum.rate);
    const double borrow_cost = uniform(random, stratum.borrow_cost) * problem.rate;
    problem.yield = random.between(0.0, 1.0) < stratum.no_borrow_cost ? 0.0 : borrow_cost;
    problem.volatility = log_uniform(random, stratum.volatility);

    const double interval = one_of(random, stratum.intervals);
    const double root = range.deviation / problem.volatility;
    const double longest = std::min({stratum.maturity.high, root * root,
                                     (static_cast<double>(range.dividends) + 0.5) * interval});
    if (longest < stratum.maturity.low) {
        return std::nullopt;
    }
    const double drawn =
        random.between(dp::fast::square_root(stratum.maturity.low), dp::fast::square_root(longest));
    problem.maturity = drawn * drawn;

    const double last = problem.maturity - closest_date;
    const bool paid = random.between(0.0, 1.0) < stratum.paid;
    double date = random.between(closest_date, paid ? std::min(interval, last) : interval);
    const double size =
        log_uniform(random, stratum.dividend) *
        (stratum.of_interest ? dp::fast::exponential(problem.rate * interval) - 1.0 : interval);
    const double dates_vary = random.between(0.0, stratum.dates_vary);
    const double amounts_vary = random.between(0.0, stratum.amounts_vary);
    while (date <= last) {
        problem.dividends.push_back(
            {date, size * random.between(1.0 - amounts_vary, 1.0 + amounts_vary)});
        date += interval * random.between(1.0 - dates_vary, 1.0 + dates_vary);
    }
    return problem;
}

// A problem where every quantity is as small or as large as the range allows.
[[nodiscard]] inline dp::fast::DividendProblem draw_corner(const DividendRange& range,
                                                           const std::vector<double>& intervals,
                                                           RowRandom& random) {
    const auto end = [&](const double low, const double high) {
        return random.between(0.0, 1.0) < 0.5 ? low : high;
    };
    dp::fast::DividendProblem problem{};
    problem.rate = end(range.rate.low, range.rate.high);
    problem.yield = problem.rate * end(range.borrow_cost.low, range.borrow_cost.high);
    const double interval = one_of(random, intervals);
    const double before_first = end(closest_date, interval);
    const double after_last = end(closest_date, interval);
    const double room = (range.maturity.high - before_first - after_last) / interval;
    const std::size_t most =
        std::min(range.dividends, 1U + static_cast<std::size_t>(std::max(0.0, room + 1e-9)));
    const std::size_t count = random.between(0.0, 1.0) < 0.5 ? 1U : most;
    const double small = 0.999 * range.small * earned(range, problem, interval);
    const double size =
        random.between(0.0, 1.0) < 0.25
            ? end(1.001 * interest_of(problem, interval), range.dividend.high)
            : std::clamp(end(range.dividend.low, small), range.dividend.low, range.dividend.high);
    for (std::size_t index = 0; index < count; ++index) {
        problem.dividends.push_back({before_first + static_cast<double>(index) * interval, size});
    }
    problem.maturity = std::clamp(problem.dividends.back().ex_time + after_last, range.maturity.low,
                                  range.maturity.high);
    problem.volatility =
        end(range.volatility.low,
            std::min(range.volatility.high,
                     0.999999 * range.deviation / dp::fast::square_root(problem.maturity)));
    return problem;
}

constexpr int most_draws = 100'000;

}  // namespace dividend_sampling

// Both are read in the order of their members.
inline std::istream& operator>>(std::istream& stream, Range& range) {
    return stream >> range.low >> range.high;
}
inline std::istream& operator>>(std::istream& stream, DividendRange& range) {
    return stream >> range.volatility >> range.maturity >> range.deviation >> range.rate >>
           range.borrow_cost >> range.dividends >> range.dividend >> range.all_dividends >>
           range.zero_spot >> range.small >> range.large >> range.spot >> range.less_borrow_cost;
}
inline std::istream& operator>>(std::istream& stream, DividendStratum& stratum) {
    std::size_t intervals = 0;
    stream >> stratum.weight >> stratum.rate >> stratum.no_borrow_cost >> stratum.borrow_cost >>
        stratum.volatility >> stratum.maturity >> stratum.paid >> stratum.dates_vary >>
        stratum.amounts_vary >> stratum.of_interest >> stratum.dividend >> intervals;
    stratum.intervals.resize(std::min<std::size_t>(intervals, 100U));
    for (double& interval : stratum.intervals) {
        stream >> interval;
    }
    return stream;
}

// A problem of the range, and random spots for it. If there is an `inner` range, the problem lies
// outside it.
[[nodiscard]] inline DividendSample sample(
    const std::vector<DividendStratum>& strata, const DividendRange& range, const std::size_t spots,
    RowRandom random, const std::optional<DividendRange>& inner = std::nullopt) {
    double total = 0.0;
    for (const DividendStratum& stratum : strata) {
        total += stratum.weight;
    }
    std::size_t index = 0;
    double target = random.between(0.0, total);
    while (index + 1U < strata.size() && target >= strata[index].weight) {
        target -= strata[index].weight;
        ++index;
    }
    for (int left = dividend_sampling::most_draws; left > 0; --left) {
        std::optional<dp::fast::DividendProblem> problem =
            dividend_sampling::draw(strata[index], range, random);
        if (!problem || !allowed(range, *problem) || (inner && allowed(*inner, *problem))) {
            continue;
        }
        DividendSample result{std::move(*problem), {}, index};
        const Range limits = allowed_spots(range, result.problem);
        for (std::size_t spot = 0; spot < spots; ++spot) {
            result.spots.push_back(
                dp::fast::exponential(dividend_sampling::uniform(random, limits)));
        }
        return result;
    }
    throw std::runtime_error("a stratum has hardly any problem inside the range");
}

// A problem at the corners of the range, with one random spot and one at an end of the range.
[[nodiscard]] inline DividendSample sample_corner(const std::vector<double>& intervals,
                                                  const DividendRange& range, RowRandom random) {
    for (int left = dividend_sampling::most_draws; left > 0; --left) {
        dp::fast::DividendProblem problem =
            dividend_sampling::draw_corner(range, intervals, random);
        if (!allowed(range, problem)) {
            continue;
        }
        const Range limits = allowed_spots(range, problem);
        const double inside = dividend_sampling::uniform(random, limits);
        const double end = random.between(0.0, 1.0) < 0.5 ? limits.low : limits.high;
        return {std::move(problem), {dp::fast::exponential(inside), dp::fast::exponential(end)}, 0};
    }
    throw std::runtime_error("no corner lies inside the range");
}
