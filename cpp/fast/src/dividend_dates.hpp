#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "dp/finite_difference_pde.hpp"
#include "numbers.hpp"

// The dividends that a stock pays before one expiry, and what the formulas need to know about them.
namespace dp::fast {

// Sixteen places have to hold the dividends, the strike, and the stock.
inline constexpr std::size_t most_dividends = wide - 2U;

// What an option has in common with all others that expire on the same day.
struct ExpiryTerms {
    double rate;
    double borrow;  // the yield of the stock, which stands for a borrow cost
    double maturity;
    std::span<const dp::CashDividend> dividends;  // sorted, and paid before expiry
};
// Returns the terms, or throws if the formulas do not hold for them. This is no promise about how
// accurate a price is.
[[nodiscard]] inline const ExpiryTerms& checked(const ExpiryTerms& terms) {
    bool valid = terms.rate > 0.0 && terms.borrow >= 0.0 && terms.borrow < terms.rate &&
                 std::isfinite(terms.rate) && std::isfinite(terms.maturity);
    double before = 0.0;
    for (const dp::CashDividend& dividend : terms.dividends) {
        valid &= dividend.ex_time > before && dividend.amount > 0.0;
        before = dividend.ex_time;
    }
    if (!valid || !(terms.maturity > before) || terms.dividends.size() > most_dividends) {
        throw std::invalid_argument("no formula for this rate, borrow cost, date, or dividend");
    }
    return terms;
}

// --- Groups of dividends -------------------------------------------------------------------------
//
// At a time after several dividends, the stock is the lognormal stock without dividends, less the
// dividends, which have grown since. To keep the formulas short, dividends are gathered in at most
// three groups. Each group acts like one dividend with their total value on their mean date.

inline constexpr std::size_t most_groups = 3;
// Far below the value of any dividend. It keeps empty groups from dividing by zero.
inline constexpr float empty = 1e-12F;

// The dividends that are paid before some time. All sums weight a dividend by its value.
template <class V, std::size_t Groups>
struct EarlierDividends {
    std::array<V, Groups> value;    // in units of the spot, grown back to today
    std::array<V, Groups> date;     // mean ex-date of the group
    std::array<V, Groups> overlap;  // the sum over all of them of the earlier of two dates: that of
                                    // the other dividend, and that of the group
    V dates;                        // the sum of their ex-dates
    V pairs;                        // the sum over all pairs of the earlier ex-date
};

// Of `count` dividends, the first group holds those before edge 0, the second one those before
// edge 1, and the third one the rest.
struct GroupEdges {
    alignas(64) std::array<std::array<std::int32_t, wide>, 2> by_count{};  // [edge][count]
    alignas(64) std::array<std::array<std::int32_t, wide>, wide> begin{};  // [count][group]
    alignas(64) std::array<std::array<std::int32_t, wide>, wide> end{};
    constexpr GroupEdges() {
        for (std::size_t count = 0; count < wide; ++count) {
            const std::size_t first = count < 3U ? (count > 0U ? 1U : 0U) : count / 3U;
            const std::size_t second = count < 3U ? count : 2U * count / 3U;
            by_count[0][count] = static_cast<std::int32_t>(first);
            by_count[1][count] = static_cast<std::int32_t>(second);
            // All groups but the first three are empty.
            begin[count].fill(static_cast<std::int32_t>(count));
            end[count].fill(static_cast<std::int32_t>(count));
            begin[count][0] = 0;
            begin[count][1] = end[count][0] = static_cast<std::int32_t>(first);
            begin[count][2] = end[count][1] = static_cast<std::int32_t>(second);
        }
    }
};
inline constexpr GroupEdges group_edges;

// --- One expiry ----------------------------------------------------------------------------------

// Place i of a vector belongs to dividend i, and to the period that ends with it. Place `count`
// belongs to the period before expiry. All amounts are in units of the spot.
template <bool greeks>
struct DividendDates {
    using Scalar = RateNumber<greeks, float>;
    using Vector = RateNumber<greeks, Wide>;

    DividendDates(const ExpiryTerms& terms, const double per_spot)
        : count(terms.dividends.size()),
          maturity(static_cast<float>(terms.maturity)),
          borrow(static_cast<float>(terms.borrow)) {
        value_in(rate) = static_cast<float>(terms.rate);
        if constexpr (greeks) {
            rate.others[0] = 1.0F;
        }
        growth = rate - borrow;
        life = maturity;
        if (count == 0U) {
            return;
        }
        last_ex_date = static_cast<float>(terms.dividends[count - 1U].ex_time);
        life = static_cast<float>(terms.maturity - terms.dividends[count - 1U].ex_time);

        const Columns columns = columns_of(terms.dividends);
        amount = columns.amounts * static_cast<float>(per_spot);
        to = with(columns.dates, count, maturity);
        from = __builtin_shufflevector(Wide{}, to, 0, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                                       27, 28, 29, 30);
        value = amount * quick_exponential(-(growth * to));
        const auto before = [](const Vector& x) {
            return part_by_part(x, [](const Wide part) { return sums_before(part); });
        };
        paid = before(value);
        dates = before(value * to);
        // Every pair of different dividends counts twice, with the earlier of both dates.
        pairs = before(value * (2.0F * dates + value * to));
        all_paid = at_place(paid, count);
        all_dates = at_place(dates, count);
        all_pairs = at_place(pairs, count);
    }

    // The groups for the period that belongs to each place.
    [[nodiscard]] EarlierDividends<Vector, most_groups> earlier() const {
        const auto up_to = [](const Vector& x, const std::size_t edge) {
            return take(x, load_vector_of_places(group_edges.by_count[edge]));
        };
        const std::array<Vector, 2> paid_by{up_to(paid, 0), up_to(paid, 1)};
        const std::array<Vector, 2> dates_by{up_to(dates, 0), up_to(dates, 1)};
        const std::array<Vector, 2> pairs_by{up_to(pairs, 0), up_to(pairs, 1)};
        const auto split = [](const Vector& all_, const std::array<Vector, 2>& by) {
            return std::array<Vector, 3>{by[0], Vector(by[1] - by[0]), Vector(all_ - by[1])};
        };
        EarlierDividends<Vector, most_groups> result;
        result.value = split(paid, paid_by);
        const std::array<Vector, 3> sum_of_dates = split(dates, dates_by);
        const std::array<Vector, 3> sum_of_pairs = split(pairs, pairs_by);
        std::array<Vector, 3> per_value;
        for (std::size_t g = 0; g < most_groups; ++g) {
            per_value[g] = reciprocal(Vector(result.value[g] + empty));
            result.date[g] = sum_of_dates[g] * per_value[g];
        }
        result.overlap = {
            Vector(sum_of_pairs[0] * per_value[0] + result.date[0] * (paid - paid_by[0])),
            Vector((sum_of_pairs[1] * per_value[1] - dates_by[0]) +
                   result.date[1] * (paid - paid_by[1])),
            Vector(sum_of_pairs[2] * per_value[2] - dates_by[1])};
        result.dates = dates;
        result.pairs = pairs;
        return result;
    }

    // The groups for the period before expiry. Here, place g belongs to group g.
    struct AtExpiry {
        Vector value;
        Vector date;
        Vector overlap;
        Vector own;  // the mean, over all pairs in the group, of the earlier date
    };
    [[nodiscard]] AtExpiry at_expiry() const {
        const WideBits begin = load_vector_of_places(group_edges.begin[count]);
        const WideBits end = load_vector_of_places(group_edges.end[count]);
        const Vector paid_by = take(paid, end);
        const Vector dates_before = take(dates, begin);
        AtExpiry result;
        result.value = paid_by - take(paid, begin);
        const Vector per_value = reciprocal(Vector(result.value + empty));
        result.date = (take(dates, end) - dates_before) * per_value;
        const Vector mean = (take(pairs, end) - take(pairs, begin)) * per_value - dates_before;
        result.own = (mean - dates_before) * per_value;
        result.overlap = mean + result.date * (all_paid - paid_by);
        return result;
    }

    std::size_t count;
    float maturity;
    float borrow;  // Rho is for a fixed borrow cost.
    Scalar rate;
    Scalar growth;              // the rate less the borrow cost
    float last_ex_date = 0.0F;  // zero without dividends
    float life;                 // the time from there to expiry

    // Everything below is only there with dividends.
    Wide from{};  // of the period
    Wide to{};
    Wide amount{};  // of the dividend
    Vector value;   // of the dividend, grown back to today
    // Sums over the dividends that are paid before the period, weighted by value.
    Vector paid;
    Vector dates;
    Vector pairs;
    // The same over all dividends.
    Scalar all_paid;
    Scalar all_dates;
    Scalar all_pairs;

   private:
    [[nodiscard]] static WideBits load_vector_of_places(
        const std::array<std::int32_t, wide>& places) {
        return std::bit_cast<WideBits>(places);
    }

    struct Columns {
        Wide dates;
        Wide amounts;
    };
    [[nodiscard]] static Columns columns_of(const std::span<const dp::CashDividend> dividends) {
#if defined(DP_FAST_AVX512)
        static_assert(sizeof(dp::CashDividend) == 2U * sizeof(double));
        // Numbers behind the last dividend are not read. Their addresses are no valid pointers.
        const auto source = reinterpret_cast<std::uintptr_t>(dividends.data());
        const std::uint32_t used = (1U << (2U * dividends.size())) - 1U;
        const auto part = [&](const std::size_t which) {
            const auto mask = static_cast<__mmask8>(used >> (8U * which));
            const auto* const from = reinterpret_cast<const void*>(source + 64U * which);
            return _mm512_cvtpd_ps(_mm512_maskz_loadu_pd(mask, from));
        };
        const auto both = [&](const std::size_t which) {
            return std::bit_cast<Wide>(
                _mm512_insertf32x8(_mm512_castps256_ps512(part(which)), part(which + 1U), 1));
        };
        const Wide low = both(0);
        const Wide high = both(2);
        return {take(low, high, 2 * all_places), take(low, high, 2 * all_places + 1)};
#else
        alignas(64) std::array<float, wide> dates{};
        alignas(64) std::array<float, wide> amounts{};
        for (std::size_t j = 0; j < dividends.size(); ++j) {
            dates[j] = static_cast<float>(dividends[j].ex_time);
            amounts[j] = static_cast<float>(dividends[j].amount);
        }
        return {load_vector<Wide>(dates.data()), load_vector<Wide>(amounts.data())};
#endif
    }
};

}  // namespace dp::fast
