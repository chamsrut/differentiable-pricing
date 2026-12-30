#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include "dividend_european.hpp"
#include "dividend_first_period.hpp"
#include "dividend_near_zero.hpp"
#include "dividend_waiting.hpp"

// One put on a stock with cash dividends. The sixteen places of a vector hold its dividends, or the
// points of an integral.
namespace dp::fast {

// Takes the boundary as the pricer has it, see OwnBoundary in dividend_formula.hpp. Here a test
// also learns which period each place belongs to. The period before expiry comes last.
struct OwnBoundaries {
    // For the put right after the first ex-date.
    [[nodiscard]] OwnBoundaries after_first(const double /*log_strike*/) const { return {}; }

    template <class Time, class Level>
    [[nodiscard, gnu::always_inline]] const Level& operator()(const WideBits, const Time&,
                                                              const Level& log_boundary) const {
        return log_boundary;
    }
};

// What a network or a classical method finds for one put.
template <bool greeks>
struct SingleCorrections {
    using Vector = Number<greeks, Wide>;

    // The boundary at `last_points`: ln(strike / boundary) in units of the volatility.
    Vector gaps;
    // For each period, its terms in the first places, and then their sum.
    std::array<Vector, most_dividends> terms;
    // How these gaps change per year from day to day, without dividends. First, the points move
    // along a boundary that stays where it is. Second, the boundary moves at each of these times.
    Wide gaps_by_date{};
    Wide moved_gaps{};
    // How the terms of the first period and their sum change per year, because it gets shorter.
    Wide first_terms_by_date{};
};

// One put. It does not copy the dividends of `terms`, so they have to stay in memory.
template <bool greeks>
class SinglePut {
   public:
    using Scalar = Number<greeks, float>;
    using Rated = RateNumber<greeks, Wide>;
    using Vector = Number<greeks, Wide>;
    using SpotScalar = SpotNumber<greeks, float>;
    using SpotVector = SpotNumber<greeks, Wide>;
    using DatedScalar = DatedNumber<greeks, float>;
    using DatedSpotScalar = DatedSpotNumber<greeks, float>;

    SinglePut(const ExpiryTerms& terms, const double spot, const double strike,
              const double volatility)
        : terms_(checked(terms)),
          spot_(spot),
          strike_(strike / spot),
          log_strike_(logarithm(strike_)),
          dates_(terms, 1.0 / spot),
          option_{dates_.rate,
                  dates_.growth,
                  dates_.borrow,
                  Wide{} + static_cast<float>(strike_),
                  Wide{} + static_cast<float>(log_strike_),
                  Volatility<greeks>(Wide{} + static_cast<float>(volatility))},
          first_(dates_.count) {
        if (!(spot > 0.0 && strike_ > 0.0 && volatility > 0.0) || !std::isfinite(strike_) ||
            !std::isfinite(volatility)) {
            throw std::invalid_argument("no formula for this spot, strike, or volatility");
        }
        if (dates_.count > 0U) {
            at_expiry_ = dates_.at_expiry();
        }
    }

    // --- The start curves ---

    void start() {
        Scalar volatility{};
        Scalar per_volatility{};
        value_in(volatility) = option_.volatility.value[0];
        value_in(per_volatility) = option_.volatility.per[0];
        if constexpr (greeks) {
            volatility.others[1] = 1.0F;
            per_volatility.others[1] = -per_volatility.value * per_volatility.value;
        }
        const LateCurve<Vector, Scalar> curve(volatility, per_volatility, dates_.rate,
                                              dates_.borrow, dates_.life);
        start_gaps_ = curve.gaps(
            Wide(std::sqrt(dates_.life) * load_vector<Wide>(last_points.root.data())),
            Wide(curve.log_root_of_life + load_vector<Wide>(last_points.log_root.data())));
        if (dates_.count == 0U) {
            if constexpr (greeks) {
                find_start_by_date(curve.log_root_of_life);
            }
            return;
        }
        const Wide length = dates_.to - dates_.from;
        curves_.find_waits(reciprocal(dates_.rate),
                           dates_.amount * static_cast<float>(1.0 / strike_), length);
        const std::uint32_t active = bits_of(curves_.active) & ((1U << dates_.count) - 1U);
        if (active == 0U) {
            return;
        }
        first_ = static_cast<std::size_t>(std::countr_zero(active));
        late_ = late_polynomial(curve, dates_.life, dates_.maturity);
        const Vector at_end = late_(maximum(dates_.maturity - dates_.to, all<Wide>(1e-9)));
        // Every period begins where the one before it ends, and the first one today.
        const Vector at_beginning = part_by_part(at_end, late_.at_longest(), shifted);
        curves_.begin(option_.volatility, length);
        curves_.add_late(at_beginning, at_end);
        curves_.after = levels(curves_.rise, start_gaps_);
        if (dates_.borrow > 0.0F) {
            // Behind the last ex-date, there is no limit.
            const WideBits inner = all_places < static_cast<std::int32_t>(dates_.count) - 1;
            curves_.keep_below(part_by_part(curves_.per_highest(dates_), [&](const Wide part) {
                return only(inner, take(part, (all_places + 1) & 15));
            }));
            curves_.add_borrow_cost(dates_, option_.volatility);
        }
        if constexpr (greeks) {
            if (first_ == 0U) {
                later_beginning_ =
                    curves_.later_beginning(jet::value(late_.slope_at_longest(dates_.maturity)));
            }
        }
    }

    // --- The boundary with all corrections ---

    void finish(const SingleCorrections<greeks>& found) {
        last_ = option_.log_strike - option_.volatility.times(found.gaps);
        gaps_by_date_ = found.gaps_by_date;
        moved_gaps_ = found.moved_gaps;
        first_terms_by_date_ = found.first_terms_by_date;
        if (first_ == dates_.count) {
            return;
        }
        Vector sums{};
        for (std::size_t i = first_; i < dates_.count; ++i) {
            terms_of_[i] = found.terms[i];
            sums = part_by_part(sums, terms_of_[i], [&](const Wide x, const Wide terms) {
                return with(x, i, terms, correction_terms);
            });
        }
        const Vector rise = curves_.rise + curves_.unit * sums;
        use(levels(rise, found.gaps), jet::value(rise));
        rise_today_ = at_place(rise, 0U);
    }
    // Sets the boundary right after each ex-date, in units of the strike. From there and the
    // dividend, its logarithm rises by `risen` to the beginning of the period.
    void use(const Vector& after, const Wide risen) {
        curves_.after = after;
        curves_.base = quick_logarithm(Vector(after + curves_.amount)) + option_.log_strike;
        curves_.risen = risen;
    }

    // Whether anyone exercises right now, at some spot.
    [[nodiscard]] bool exercise_pays() const { return dates_.count == 0U || first_ == 0U; }
    // If so, the log of today's boundary in units of the spot.
    [[nodiscard]] DatedScalar boundary_today() const {
        const bool alone = dates_.count == 0U;
        auto today = as<DatedScalar>(alone ? at_place(last_, LastPoints::points)
                                           : at_place(curves_.base, 0U) + rise_today_);
        if constexpr (greeks) {
            today.others[date_input] =
                alone ? -option_.volatility.value[0] *
                            (gaps_by_date_ + moved_gaps_)[LastPoints::points]
                      : later_beginning_.rise[0] +
                            curves_.unit.value[0] * first_terms_by_date_[correction_terms];
        }
        return today;
    }
    [[nodiscard]] bool exercised() const {
        return exercise_pays() && jet::value(boundary_today()) >= 0.0F;
    }

    // --- The value ---

    // The price, or all Greeks, in the units of the spot and strike that the constructor got.
    [[nodiscard]] Quote<greeks> quote() const { return quote_if<true>(); }
    // The same if nobody may exercise the put right now, even below today's boundary. Training
    // needs it: near the boundary, the delta jumps when the boundary passes the spot, but not this
    // one.
    [[nodiscard]] Quote<greeks> quote_of_waiting() const { return quote_if<false>(); }

    // What the put is worth if nobody exercises it right now, without the scale at today's boundary
    // (see ScalingReach). A test can set the boundary.
    template <class Level = OwnBoundaries>
    [[nodiscard]] OptionValue<greeks> held(const Level& level = {}) const {
        return total_of(parts(level));
    }
    struct Parts {
        OptionValue<greeks> waiting;  // if nobody exercises before the first ex-date
        DatedSpotScalar first;        // what exercise before it adds
    };
    // The same in two parts.
    template <class Level = OwnBoundaries>
    [[nodiscard]] Parts parts(const Level& level = {}) const {
        AfterFirst<Level> later(*this, level);
        return held_in_parts(level, later);
    }

    [[nodiscard]] OptionValue<greeks> european() const {
        return european_put<greeks>(dates_, at_expiry_, terms_, option_.volatility, strike_,
                                    log_strike_);
    }

    // What the pricer decides for this put, with a bit for each period. While the spot or the
    // volatility changes, the price can only jump where one of these changes.
    struct Choices {
        bool exercised;
        bool surely;              // exercised, and waiting_loses() without a look at its value
        std::uint32_t used;       // periods with exercise at prices that matter
        std::uint32_t certain;    // those that begin with certain exercise
        std::uint32_t rich;       // those with twice as many points
        std::size_t today;        // how many vectors the points of the first period fill
        std::uint32_t worthless;  // those that end with a dividend that may be all that is left
        std::uint64_t later;  // the same right after the first ex-date, see dividend_waiting.hpp
        [[nodiscard]] bool operator==(const Choices&) const = default;
    };
    [[nodiscard]] Choices choices() const {
        Choices result = own_choices();
        result.surely = result.exercised && waiting_loses();
        if (may_exercise_after_first()) {
            const OwnBoundaries level;
            AfterFirst<OwnBoundaries> after(*this, level);
            Noted<AfterFirst<OwnBoundaries>> noted{after, 1U};
            (void)held_in_parts(level, noted);
            result.later = noted.mark;
        }
        return result;
    }

    [[nodiscard]] const DividendDates<greeks>& dates() const { return dates_; }
    // Nobody exercises before this period. If exercise pays only after the last ex-date, this is
    // the number of dividends.
    [[nodiscard]] std::size_t first() const { return first_; }
    [[nodiscard]] const Option<greeks>& option() const { return option_; }
    [[nodiscard]] const PeriodCurve<greeks>& curves() const { return curves_; }
    [[nodiscard]] const Vector& start_gaps() const { return start_gaps_; }
    [[nodiscard]] Wide start_gaps_by_date() const { return start_by_date_; }
    // How the numbers at the beginning of the first period change from day to day, if exercise pays
    // there.
    [[nodiscard]] const LaterBeginning& later_beginning() const { return later_beginning_; }
    // How much higher the log of the start curve is for every year that is left, right after the
    // ex-date of each period.
    [[nodiscard]] Vector later_slopes() const {
        const Scalar last =
            at_place(Vector(-option_.volatility.times(late_.slope_at_shortest(dates_.life))), 0U);
        const Vector next = part_by_part(
            curves_.slope(), [](const Wide part) { return take(part, (all_places + 1) & 15); });
        return with(next, dates_.count - 1U, last);
    }

    // Whether someone exercises right after the first ex-date, at some spot.
    [[nodiscard]] bool may_exercise_after_first() const {
        return dates_.count == 1U || (dates_.count > 1U && first_ < dates_.count &&
                                      ((bits_of(curves_.active) >> 1U) & 1U) != 0U);
    }
    [[nodiscard]] FirstExDate<greeks> first_ex_date() const {
        const CashDividend& dividend = terms_.dividends[0];
        const double next = dates_.count > 1U ? terms_.dividends[1].ex_time : terms_.maturity;
        FirstExDate<greeks> date{
            dividend.ex_time, next - dividend.ex_time, strike_, dividend.amount / spot_, {}, {}};
        if (dates_.count > 1U) {
            date.boundary = at_place(curves_.after, 0U);
            date.level = at_place(curves_.base, 0U);
        } else {
            const Vector after = quick_exponential(last_);
            const Vector level = quick_logarithm(Vector(after + static_cast<float>(date.dividend)));
            date.boundary = at_place(after, LastPoints::points) * static_cast<float>(1.0 / strike_);
            date.level = at_place(level, LastPoints::points);
        }
        return date;
    }

   private:
    // What the pricer decides without the correction of dividend_waiting.hpp.
    [[nodiscard]] Choices own_choices() const {
        Choices result{exercised(), false, 0U, 0U, 0U, 0U, may_lose_all(), 0U};
        if (first_ < dates_.count) {
            const Placement placed = dates_.borrow > 0.0F
                                         ? placement<true>(option_, curves_, period_times())
                                         : placement<false>(option_, curves_, period_times());
            result.used = used(placed);
            result.certain = result.used & bits_of(placed.top < jet::value(curves_.beginning.p));
            result.rich = result.used & placed.demanding & ~1U;
            result.today = (result.used & 1U) != 0U ? first_points().vectors : 0U;
        }
        return result;
    }

    // --- The put right after the first ex-date ---

    // The put `today` at that time, with the same boundary, if the stock then costs `spot`. `terms`
    // are what is left of its terms.
    SinglePut(const SinglePut& today, const ExpiryTerms& terms, const double spot)
        : SinglePut(terms, spot, today.strike_ * today.spot_,
                    static_cast<double>(today.option_.volatility.value[0])) {
        const auto higher = static_cast<float>(log_strike_ - today.log_strike_);
        last_ = today.last_ + higher;
        if (dates_.count == 0U) {
            return;
        }
        late_ = today.late_;
        static_cast<PeriodBoundary<greeks>&>(curves_) = today.curves_.after_first();
        curves_.base = curves_.base + higher;
        const std::uint32_t active = bits_of(curves_.active) & ((1U << dates_.count) - 1U);
        if (active != 0U) {
            first_ = static_cast<std::size_t>(std::countr_zero(active));
        }
        for (std::size_t i = first_; i < dates_.count; ++i) {
            terms_of_[i] = today.terms_of_[i + 1U];
        }
    }
    // How much more it pays to exercise at that time than to hold the put. All in units of the
    // strike. `today` and `level` have to stay in memory. The points of dividend_waiting.hpp do not
    // depend on today's spot, so each gain is computed once.
    template <class Level>
    class AfterFirst {
       public:
        AfterFirst(const SinglePut& today, const Level& level) : today_(today), level_(level) {}

        [[nodiscard]] SpotScalar gain(const std::size_t point, const double stock) {
            if (!known_[point]) {
                gains_[point] = gain_at(stock);
                known_[point] = true;
            }
            return gains_[point];
        }
        // The put in the last call that computed something.
        [[nodiscard]] const SinglePut& put() const { return *put_; }

       private:
        [[nodiscard]] SpotScalar gain_at(const double stock) {
            const SinglePut& put = at(stock);
            const Parts parts = put.formula(level_.after_first(put.log_strike_));
            const OptionValue<greeks> held = total_of(parts);
            SpotScalar result{};
            if constexpr (greeks) {
                result = -static_cast<float>(stock) * held.parts;
                result.spot[0] -= static_cast<float>(stock);
                result.spot[1] -= static_cast<float>(stock);
            }
            value_in(result) = static_cast<float>((1.0 - stock) - stock * held.value);
            return result;
        }
        [[nodiscard]] const SinglePut& at(const double stock) {
            const double spot = stock * (today_.strike_ * today_.spot_);
            if (put_) {
                put_->move_to(spot);
                return *put_;
            }
            const ExpiryTerms& terms = today_.terms_;
            const double time = terms.dividends[0].ex_time;
            const std::size_t count = terms.dividends.size() - 1U;
            for (std::size_t i = 0; i < count; ++i) {
                const dp::CashDividend& dividend = terms.dividends[i + 1U];
                dividends_[i] = {dividend.ex_time - time, dividend.amount};
            }
            const std::span<const dp::CashDividend> left(dividends_.data(), count);
            return put_.emplace(
                SinglePut(today_, {terms.rate, terms.borrow, terms.maturity - time, left}, spot));
        }

        const SinglePut& today_;
        const Level& level_;
        std::array<dp::CashDividend, most_dividends> dividends_;
        std::optional<SinglePut> put_;
        std::array<SpotScalar, WaitingPoints::used> gains_;
        std::array<bool, WaitingPoints::used> known_{};
    };
    // The same, and it notes every decision.
    template <class Later>
    struct Noted {
        Later& later;
        std::uint64_t mark;
        [[nodiscard]] SpotScalar gain(const std::size_t point, const double stock) {
            const SpotScalar result = later.gain(point, stock);
            const Choices made = later.put().own_choices();
            for (const std::uint64_t part :
                 {std::uint64_t{made.used}, std::uint64_t{made.certain}, std::uint64_t{made.rich},
                  std::uint64_t{made.today}, std::uint64_t{made.worthless}}) {
                mark = 1'000'003U * mark + part;
            }
            return result;
        }
    };

    // --- The two parts of the value ---

    [[nodiscard]] static OptionValue<greeks> total_of(const Parts& parts) {
        OptionValue<greeks> result = parts.waiting;
        result.value += static_cast<double>(jet::value(parts.first));
        if constexpr (greeks) {
            result.parts = result.parts + undated(parts.first);
            result.by_date += parts.first.others[date_input];
        }
        return result;
    }
    // What the formula says for this boundary.
    template <class Level>
    [[nodiscard]] Parts formula(const Level& level) const {
        const Premium early = premium(level);
        const SpotScalar later = early.later + near_zero();
        Parts result{european(), early.first};
        result.waiting.value += static_cast<double>(jet::value(later));
        if constexpr (greeks) {
            result.waiting.parts = result.waiting.parts + later;
        }
        return result;
    }
    // The same with the correction of dividend_waiting.hpp.
    template <class Level, class Later>
    [[nodiscard]] Parts held_in_parts(const Level& level, Later& later) const {
        Parts result = formula(level);
        if (may_exercise_after_first()) {
            correct_waiting<greeks>(result.waiting, first_ex_date(), dates_, terms_,
                                    option_.volatility.value[0], later);
        }
        return result;
    }

    template <bool may_exercise>
    [[nodiscard, gnu::always_inline]] Quote<greeks> quote_if() const {
        const Quote<greeks> exercise = exercised_put<greeks>(spot_, strike_ * spot_);
        if (may_exercise && exercised() && waiting_loses()) {
            return exercise;
        }
        const float volatility = option_.volatility.value[0];
        const OwnBoundaries level;
        AfterFirst<OwnBoundaries> later(*this, level);
        Parts parts = held_in_parts(level, later);
        if (exercise_pays()) {
            const DatedScalar boundary = boundary_today();
            const ScalingReach reach(volatility, dates_.maturity, dates_.to[0]);
            if (may_exercise && jet::value(boundary) >= 0.0F) {
                // Even here, waiting can be better if the network's boundary is too high.
                parts.first = {};
            } else if (jet::value(boundary) > -reach.width) {
                const DatedSpotScalar scale =
                    reach.template scale<greeks>(boundary, excess_at(boundary, level, later));
                if constexpr (greeks) {
                    // First its whole change from day to day, and then what theta_of() leaves out.
                    parts.first.others[date_input] +=
                        without_exercise(dates_, volatility, parts.first);
                    parts.first = parts.first * scale;
                    parts.first.others[date_input] -=
                        without_exercise(dates_, volatility, parts.first);
                } else {
                    parts.first *= scale;
                }
            }
        }
        const OptionValue<greeks> held = total_of(parts);
        if (may_exercise && held.value <= strike_ - 1.0) {
            return exercise;
        }
        return quote_of(terms_, spot_, static_cast<double>(volatility), held);
    }

    // Whether waiting for the first ex-date surely is worth less than exercising right now. Right
    // after that date, the put is worth what exercise pays up to its boundary b, and at most
    // strike - b above it. So the value of waiting is at most that of the plan to exercise then in
    // any case, and of a call on the stock with a strike of b plus the dividend. Without dividends,
    // it is the European price. The computed value of waiting only exceeds this bound if a boundary
    // is far off. That did not happen for 2 million puts with four networks from test trainings.
    [[nodiscard]] bool waiting_loses() const {
        if (dates_.count == 0U) {
            return european().value <= strike_ - 1.0;
        }
        if (!may_exercise_after_first()) {
            return false;
        }
        const FirstExDate<greeks> date = first_ex_date();
        const double plan = plan_to_exercise(date, terms_).value;
        const auto time = static_cast<float>(date.time);
        const float deviation = option_.volatility.value[0] * std::sqrt(time);
        const float rise = jet::value(date.level);
        const float z = (rise - jet::value(dates_.growth) * time) / deviation + 0.5F * deviation;
        const Wide chance = quick_normal(Wide{deviation - z, -z}).cdf;
        const Wide paid = quick_exponential(
            Wide{0.0F, rise} -
            Wide{static_cast<float>(terms_.borrow), static_cast<float>(terms_.rate)} * time);
        return plan + static_cast<double>(paid[0] * chance[0] - paid[1] * chance[1]) <
               strike_ - 1.0;
    }

    // How much too high the formula is at today's boundary, where holding the put is worth what
    // exercising it pays. As a share of what exercise before the first ex-date earns there.
    template <class Level, class Later>
    [[nodiscard, gnu::noinline]] DatedScalar excess_at(const DatedScalar& log_boundary,
                                                       const Level& level, Later& later) const {
        SinglePut there = *this;
        there.move_to(spot_ * exponential(static_cast<double>(jet::value(log_boundary))));
        const auto [waiting, first] = there.held_in_parts(level, later);
        const float earned = jet::value(first);
        if (!(earned > 0.0F)) {
            return {};
        }
        const auto error =
            static_cast<float>(waiting.value + static_cast<double>(earned) - (there.strike_ - 1.0));
        DatedScalar result{};
        if constexpr (greeks) {
            // Both change with the inputs, and because the boundary moves.
            const float volatility = option_.volatility.value[0];
            const auto along = [&](const auto& parts, const float by_date, const float by_spot) {
                const std::array<float, greek_inputs + 1> by{parts.others[0], parts.others[1],
                                                             by_date};
                DatedScalar x{};
                for (std::size_t i = 0; i < by.size(); ++i) {
                    x.others[i] = by[i] + by_spot * log_boundary.others[i];
                }
                return x;
            };
            DatedScalar below = along(
                first, first.others[date_input] + without_exercise(there.dates_, volatility, first),
                first.spot[0]);
            DatedScalar above =
                along(
                    waiting.parts,
                    static_cast<float>(theta_of(terms_, static_cast<double>(volatility), waiting)),
                    waiting.parts.spot[0] + 1.0F) +
                below;
            below.value = earned;
            above.value = error;
            result = above * reciprocal(below);
        } else {
            result = error / earned;
        }
        return at_most(at_least(result, 1.0F - most_scale), 1.0F);
    }
    // The same put and the same boundary for another spot.
    void move_to(const double spot) {
        strike_ *= spot_ / spot;
        spot_ = spot;
        const double log_strike = logarithm(strike_);
        const auto higher = static_cast<float>(log_strike - log_strike_);
        log_strike_ = log_strike;
        option_.strike = Wide{} + static_cast<float>(strike_);
        option_.log_strike = Wide{} + static_cast<float>(log_strike_);
        dates_ = DividendDates<greeks>(terms_, 1.0 / spot);
        if (dates_.count > 0U) {
            at_expiry_ = dates_.at_expiry();
        }
        last_ = last_ + higher;
        curves_.base = curves_.base + higher;
    }

    // How the start gaps change from day to day, without dividends.
    void find_start_by_date(const float log_root_of_life) {
        using ByDate = Jet<Wide, 0, 1>;
        const float root = std::sqrt(dates_.life);
        const LateCurve<Wide, float> curve(option_.volatility.value[0], option_.volatility.per[0],
                                           jet::value(dates_.rate), dates_.borrow, dates_.life);
        const ByDate roots{root * load_vector<Wide>(last_points.root.data()),
                           {},
                           {(-0.5F / root) * load_vector<Wide>(last_points.root.data())}};
        const ByDate logs{log_root_of_life + load_vector<Wide>(last_points.log_root.data()),
                          {},
                          {Wide{} - 0.5F / dates_.life}};
        start_by_date_ = curve.gaps(roots, logs).others[0];
    }
    // The boundary right after each ex-date, from how much it rises in each period. `gaps` give the
    // level at the last ex-date.
    [[nodiscard]] Vector levels(const Vector& rise, const Vector& gaps) const {
        const std::size_t count = dates_.count;
        const Vector last = -option_.volatility.times(gaps);
        Row<Vector> factors(
            quick_exponential(part_by_part(rise, last, [&](const Wide x, const Wide y) {
                return with(x, count, y, LastPoints::points);
            })));
        alignas(64) std::array<float, wide> amounts;
        store_vector<Wide>(amounts.data(), curves_.amount);
        reload(factors);
        reload(amounts);
        Vector after = as<Vector>(all<Wide>(1.0));
        typename Row<Vector>::Scalar level = factors[count];
        for (std::size_t i = count; i-- > 0U;) {
            after = with(after, i, level);
            level = (level + amounts[i]) * factors[i];
        }
        return after;
    }

    // --- The integrals ---

    // What early exercise is worth.
    struct Premium {
        DatedSpotScalar first{};  // before the first ex-date
        SpotScalar later{};
    };
    template <class Level>
    [[nodiscard]] Premium premium(const Level& level) const {
        return dates_.borrow > 0.0F ? premium_with<true>(level) : premium_with<false>(level);
    }
    // What the premium and the European price leave out, see dividend_near_zero.hpp. That is
    // almost always nothing.
    [[nodiscard]] SpotScalar near_zero() const {
        const std::uint32_t matters = may_lose_all();
        if (matters == 0U) {
            return {};
        }
        return dates_.borrow > 0.0F ? near_zero_with<true>(matters)
                                    : near_zero_with<false>(matters);
    }

    // Log of the spot without the dividends that are paid before each period.
    [[nodiscard]] Wide net_stock() const {
        return quick_logarithm(maximum(1.0F - jet::value(dates_.paid), all<Wide>(0.05)));
    }
    [[nodiscard]] PeriodTimes<Wide> period_times() const {
        return {dates_.from, dates_.to, dates_.maturity - dates_.to, dates_.amount, net_stock()};
    }
    // The periods in which someone exercises at prices that matter.
    [[nodiscard]] std::uint32_t used(const Placement& placed) const {
        return bits_of(placed.height > 0.0F) & ((1U << dates_.count) - 1U);
    }
    // The points of the first period. If the spot is close to today's boundary, the integrand is
    // steep there.
    [[nodiscard]] const PointRule& first_points() const {
        const float distance =
            (jet::value(curves_.base)[0] + curves_.risen[0]) * option_.volatility.per[0];
        const float square = distance * distance;
        if (square < closest * closest * dates_.to[0]) {
            return rules.sixty_four;
        }
        const bool more =
            square < close * close * dates_.to[0] || jet::value(option_.rate) * dates_.to[0] > much;
        return more ? rules.thirty_two : rules.sixteen;
    }
    // The dividends that may be worth more than a third of the stock when they are paid.
    [[nodiscard]] std::uint32_t may_lose_all() const {
        if (dates_.count == 0U) {
            return 0U;
        }
        // The stock before the ex-date against three times the dividend, in standard deviations.
        // The first test is a quick one, because (1 - x / 8)^8 is less than exp(-x).
        const Wide volatility = option_.volatility.value;
        const float widest = volatility[0] * std::sqrt(dates_.last_ex_date);
        float bound = std::max(1.0F - widest * (4.5F + 0.5F * widest) * 0.125F, 0.0F);
        bound *= bound;
        bound *= bound;
        bound *= bound;
        if (bits_of(3.0F * dates_.amount > (1.0F - jet::value(dates_.paid)) * bound) == 0U) {
            return 0U;
        }
        const Wide per_root = reciprocal_root(dates_.to);
        const Wide deviations = (quick_logarithm(Wide(3.0F * dates_.amount)) - net_stock() -
                                 jet::value(dates_.growth) * dates_.to) *
                                    (per_root * option_.volatility.per) +
                                0.5F * volatility * (dates_.to * per_root);
        const WideBits count = WideBits{} + static_cast<std::int32_t>(dates_.count);
        return bits_of((all_places < count) & (deviations > -4.5F));
    }
    template <bool Cost>
    [[nodiscard, gnu::noinline]] SpotScalar near_zero_with(std::uint32_t periods_) const {
        const EarlierDividends<Rated, most_groups> earlier = dates_.earlier();
        SpotScalar result = -1.0F * below_zero<greeks>(terms_, option_.volatility, 1.0 / spot_);
        for (; periods_ != 0U; periods_ &= periods_ - 1U) {
            const auto i = static_cast<std::size_t>(std::countr_zero(periods_));
            const BeforeExDate<greeks> at{
                dates_.to[i], dates_.amount[i],
                at_most(at_place(curves_.wait, i), dates_.to[i] - dates_.from[i])};
            result =
                result +
                total(nearly_worthless<Cost>(
                    option_,
                    earlier_at<most_groups>(earlier, WideBits{} + static_cast<std::int32_t>(i)), at,
                    load_vector<Wide>(rules.sixteen.node.data()),
                    load_vector<Wide>(rules.sixteen.weight.data())));
        }
        return result;
    }

    // The numbers for each point, whose period is in `which`.
    [[nodiscard, gnu::always_inline]] PeriodBoundary<greeks> boundary_at(
        const WideBits which, const std::size_t first, const std::size_t second) const {
        const auto of = [&](const auto& x) { return take(x, which); };
        PeriodBoundary<greeks> at;
        at.active = of(curves_.active);
        at.wait = of(curves_.wait);
        at.unit = of(curves_.unit);
        at.longer = of(curves_.longer);
        at.deviation = of(curves_.deviation);
        at.tilt = of(curves_.tilt);
        at.beginning = {of(curves_.beginning.p), of(curves_.beginning.b),
                        of(curves_.beginning.slope), of(curves_.beginning.width),
                        of(curves_.beginning.rise)};
        at.late_rest = of(curves_.late_rest);
        // The terms of the second period are behind those of the first one.
        const WideBits from = (which != static_cast<std::int32_t>(first)) & 16;
        for (std::size_t k = 0; k < correction_terms; ++k) {
            at.terms[k] =
                part_by_part(terms_of_[first], terms_of_[second], [&](const Wide x, const Wide y) {
                    return take(x, y, from + static_cast<std::int32_t>(k));
                });
        }
        at.base = of(curves_.base);
        at.risen = of(curves_.risen);
        return at;
    }
    [[nodiscard, gnu::always_inline]] static PeriodTimes<Wide> times_at(
        const PeriodTimes<Wide>& times, const WideBits which) {
        const auto of = [&](const Wide x) { return take(x, which); };
        return {of(times.from), of(times.to), of(times.rest), of(times.amount),
                of(times.net_stock)};
    }
    [[nodiscard, gnu::always_inline]] static Placement placement_at(const Placement& at,
                                                                    const WideBits which) {
        const auto of = [&](const Wide x) { return take(x, which); };
        return {of(at.low), of(at.height), of(at.steep), of(at.top), of(at.bend), of(at.speed)};
    }
    template <std::size_t Groups>
    using EarlierByPlace = Earlier<greeks, Rated, Groups>;
    template <std::size_t Groups>
    [[nodiscard, gnu::always_inline]] EarlierByPlace<Groups> earlier_at(
        const EarlierDividends<Rated, most_groups>& all_, const WideBits which) const {
        EarlierDividends<Rated, Groups> result;
        if constexpr (Groups > 0U) {
            for (std::size_t g = 0; g < Groups; ++g) {
                result.value[g] = take(all_.value[g], which);
                result.date[g] = take(all_.date[g], which);
                result.overlap[g] = take(all_.overlap[g], which);
            }
            result.dates = take(all_.dates, which);
            result.pairs = take(all_.pairs, which);
        }
        return {result, option_.volatility};
    }
    template <bool Cost, class Level>
    [[nodiscard]] Premium premium_with(const Level& level) const {
        const std::size_t count = dates_.count;
        if (count == 0U) {
            if constexpr (greeks) {
                return {alone<Cost>(), {}};
            } else {
                return {before_expiry<Cost, 0>(level), {}};
            }
        }
        Premium result{{},
                       count == 1U   ? before_expiry<Cost, 1>(level)
                       : count == 2U ? before_expiry<Cost, 2>(level)
                                     : before_expiry<Cost, 3>(level)};
        if (first_ == count) {
            return result;
        }
        const PeriodTimes<Wide> times = period_times();
        const Placement placed = placement<Cost>(option_, curves_, times);
        const std::uint32_t active = used(placed);
        if (active == 0U) {
            return result;
        }
        Periods<Level> in{level, times, placed, {}};
        if ((active >> 1U) != 0U) {
            in.earlier = dates_.earlier();
        }
        add_for_all_periods<Cost>(result, in, active);

        if ((active & 1U) != 0U) {
            if constexpr (greeks) {
                result.first = first_period<Cost>(in, first_points());
            } else {
                result.first = result.first + periods<Cost, 0>(in, 0U, 0U, first_points());
            }
        }
        const std::uint32_t rich = placed.demanding;
        const auto is_rich = [&](const std::size_t i) { return ((rich >> i) & 1U) != 0U; };
        std::uint32_t left = active & ~1U;
        const auto next = [](std::uint32_t& some) {
            const auto i = static_cast<std::size_t>(std::countr_zero(some));
            some &= some - 1U;
            return i;
        };
        // The integrand of the second period is steep at first if the period begins soon.
        const auto begins_soon = [&](const float share) {
            return times.from[1] < share * (times.to[1] - times.from[1]);
        };
        if constexpr (Cost) {
            // Then the points of the first period are better there, too, but it takes more of them.
            const bool soon = begins_soon(0.05F);
            while (left != 0U) {
                const std::size_t i = next(left);
                const PointRule& rule =
                    i == 1U && soon ? (is_rich(i) ? rules.sixty_four : rules.thirty_two)
                                    : (is_rich(i) ? rules.even_thirty_two : rules.even_sixteen);
                result.later = result.later + one_period<Cost>(in, i, rule);
            }
        } else {
            // Two periods share a vector, unless they are rich or steep.
            const bool soon = begins_soon(0.5F);
            for (std::uint32_t alone = left & (rich | (soon ? 2U : 0U)); alone != 0U;) {
                const std::size_t i = next(alone);
                left &= ~(1U << i);
                result.later = result.later + one_period<Cost>(in, i, rules.sixteen);
            }
            while (left != 0U) {
                const std::size_t i = next(left);
                if (left == 0U) {
                    result.later = result.later + one_period<Cost>(in, i, rules.sixteen);
                    break;
                }
                const std::size_t j = next(left);
                result.later = result.later + (j > 2U ? periods<Cost, 3>(in, i, j, rules.eight)
                                                      : periods<Cost, 2>(in, i, j, rules.eight));
            }
        }
        return result;
    }

    // Whether today's boundary is close, without dividends. See CloserPoints.
    [[nodiscard]] bool needs_closer_points() const {
        const float distance = jet::value(last_)[LastPoints::points] * option_.volatility.per[0];
        return distance * distance < CloserPoints::reach * CloserPoints::reach * dates_.life;
    }

    // Between the last ex-date and expiry.
    template <bool Cost, std::size_t Groups, class Level>
    [[nodiscard, gnu::noinline, gnu::flatten]] SpotScalar before_expiry(const Level& level) const {
        EarlierDividends<Rated, Groups> earlier;
        if constexpr (Groups > 0U) {
            for (std::size_t g = 0; g < Groups; ++g) {
                const WideBits place = WideBits{} + static_cast<std::int32_t>(g);
                earlier.value[g] = take(at_expiry_.value, place);
                earlier.date[g] = take(at_expiry_.date, place);
                earlier.overlap[g] = take(at_expiry_.overlap, place);
            }
            earlier.dates = as<Rated>(dates_.all_dates);
            earlier.pairs = as<Rated>(dates_.all_pairs);
        }
        const EarlierByPlace<Groups> before(earlier, option_.volatility);
        const WideBits which = WideBits{} + static_cast<std::int32_t>(dates_.count);
        const auto at = [&](const float* const past, const float* const weight,
                            const Vector& boundary) {
            const Wide u = maximum(dates_.last_ex_date + dates_.life * load_vector<Wide>(past),
                                   all<Wide>(1e-10));
            return total(earned<Cost>(option_, before, u,
                                      level(which, Wide(dates_.maturity - u), boundary),
                                      Wide(dates_.life * load_vector<Wide>(weight))));
        };
        if constexpr (Groups == 0U) {
            if (needs_closer_points()) {
                const auto half = [&](const std::size_t start) {
                    return at(&closer_points.past[start], &closer_points.weight[start],
                              part_by_part(last_, [&](const Wide part) {
                                  return closer_points.between(part, start);
                              }));
                };
                return half(0U) + half(wide);
            }
        }
        return at(last_points.past.data(), last_points.weight.data(), last_);
    }
    // The same without any dividends, with Greeks.
    template <bool Cost>
    [[nodiscard, gnu::noinline, gnu::flatten]] DatedSpotScalar alone() const {
        FirstPeriodSums sums;
        const Wide volatility = option_.volatility.value;
        const auto add = [&](const float* const past, const float* const weight,
                             const auto& boundary) {
            const Wide u = dates_.life * load_vector<Wide>(past);
            add_earned<Cost>(
                sums, option_, maximum(u, all<Wide>(1e-10)), boundary(last_.value),
                {boundary(last_.others[0]), boundary(last_.others[1]),
                 -volatility * boundary(gaps_by_date_), -volatility * boundary(moved_gaps_)},
                dates_.life * load_vector<Wide>(weight), Wide{}, Wide{} - 1.0F / dates_.life);
        };
        if (needs_closer_points()) {
            for (std::size_t start = 0; start < CloserPoints::points; start += wide) {
                add(&closer_points.past[start], &closer_points.weight[start],
                    [&](const Wide& x) { return closer_points.between(x, start); });
            }
        } else {
            add(last_points.past.data(), last_points.weight.data(),
                [](const Wide& x) { return x; });
        }
        return total(sums.finished(option_));
    }

    template <class Level>
    struct Periods {
        const Level& level;
        const PeriodTimes<Wide>& times;
        const Placement& placed;
        EarlierDividends<Rated, most_groups> earlier;
    };

    // What the pricer finds for all periods at once.
    template <bool Cost, class Level>
    void add_for_all_periods(Premium& result, const Periods<Level>& in,
                             const std::uint32_t active) const {
        // With Greeks, the first period has its own way.
        const WideBits counts = (all_places < static_cast<std::int32_t>(dates_.count)) &
                                (all_places >= (greeks ? 1 : 0));
        const auto counted = [&](const Wide part) { return only(counts, part); };
        if constexpr (Cost) {
            if (bits_of(counts & (in.placed.top < jet::value(curves_.beginning.p))) != 0U) {
                const auto sure = part_by_part(
                    surely_earned(option_, curves_, in.times, in.placed, dates_.paid), counted);
                if constexpr (!greeks) {
                    result.first = sure[0];
                }
                result.later =
                    result.later +
                    total(part_by_part(sure, [](const Wide part) { return with(part, 0U, 0.0F); }));
            }
        }
        if constexpr (greeks) {
            if ((active >> 1U) != 0U) {
                const EarlierByPlace<most_groups> earlier(in.earlier, option_.volatility);
                const Period<Cost, greeks, Wide, Rated, most_groups> period(
                    option_, curves_, late_, in.times, in.placed, earlier);
                result.later = result.later + total(part_by_part(period.moving_end(), counted));
            }
        }
    }

    // Any period but the first. Only the dividends before it matter.
    template <bool Cost, class Level>
    [[nodiscard, gnu::always_inline]] SpotScalar one_period(const Periods<Level>& in,
                                                            const std::size_t i,
                                                            const PointRule& rule) const {
        return i == 1U   ? periods<Cost, 1>(in, i, i, rule)
               : i == 2U ? periods<Cost, 2>(in, i, i, rule)
                         : periods<Cost, 3>(in, i, i, rule);
    }

    // One period, or two that share a vector.
    template <bool Cost, std::size_t Groups, class Level>
    [[nodiscard, gnu::noinline, gnu::flatten]] SpotScalar periods(const Periods<Level>& in,
                                                                  const std::size_t first,
                                                                  const std::size_t second,
                                                                  const PointRule& rule) const {
        const WideBits which = all_places < 8 ? WideBits{} + static_cast<std::int32_t>(first)
                                              : WideBits{} + static_cast<std::int32_t>(second);
        const PeriodBoundary<greeks> boundary = boundary_at(which, first, second);
        const PeriodTimes<Wide> times = times_at(in.times, which);
        const Placement placed = placement_at(in.placed, which);
        const EarlierByPlace<Groups> earlier = earlier_at<Groups>(in.earlier, which);
        const Period<Cost, greeks, Wide, Rated, Groups> period(option_, boundary, late_, times,
                                                               placed, earlier);
        SpotScalar result{};
        for (std::size_t point = 0; point < rule.vectors * wide; point += wide) {
            result = result + total(period.at(load_vector<Wide>(rule.node.data() + point),
                                              load_vector<Wide>(rule.weight.data() + point),
                                              [&](const auto& left, const auto& own) {
                                                  return in.level(which, left, own);
                                              }));
        }
        return result;
    }

    template <bool Cost, class Level>
    [[nodiscard, gnu::noinline, gnu::flatten]] DatedSpotScalar first_period(
        const Periods<Level>& in, const PointRule& rule) const {
        const WideBits which{};
        const PeriodBoundary<true> boundary = boundary_at(which, 0U, 0U);
        const PeriodTimes<Wide> times = times_at(in.times, which);
        const Placement placed = placement_at(in.placed, which);
        FirstPeriodChanges changes;
        for (std::size_t k = 0; k < correction_terms; ++k) {
            changes.terms[k] =
                take(first_terms_by_date_, WideBits{} + static_cast<std::int32_t>(k));
        }
        changes.width =
            take(later_beginning_.width, which) * reciprocal(boundary.beginning.width.value);
        const FirstPeriod<Cost, Wide> period(option_, boundary, changes, late_, times, placed);
        FirstPeriodSums sums;
        for (std::size_t point = 0; point < rule.vectors * wide; point += wide) {
            period.add(sums, load_vector<Wide>(rule.node.data() + point),
                       load_vector<Wide>(rule.weight.data() + point));
        }
        return total(sums.finished(option_));
    }

    const ExpiryTerms terms_;
    double spot_;
    double strike_;  // in units of the spot
    double log_strike_;
    DividendDates<greeks> dates_;
    Option<greeks> option_;
    typename DividendDates<greeks>::AtExpiry at_expiry_{};
    PeriodCurve<greeks> curves_;
    LatePolynomial<Vector> late_;
    Vector start_gaps_;
    Wide start_by_date_{};
    LaterBeginning later_beginning_{};
    Vector last_;        // log of the boundary at `last_points`, in units of the spot
    std::size_t first_;  // see first()
    // What is left at zero is not known for the put right after the first ex-date.
    Scalar rise_today_{};
    // See SingleCorrections.
    std::array<Vector, most_dividends> terms_of_;
    Wide gaps_by_date_{};
    Wide moved_gaps_{};
    Wide first_terms_by_date_{};
};

}  // namespace dp::fast
