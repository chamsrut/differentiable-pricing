#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

    // Leaves out the correction of dividend_waiting.hpp from now on. Training needs that: where the
    // closed form counts, the price hardly depends on the network any more, or it even moves the
    // wrong way.
    void leave_out_closed_form() { closed_form_ = false; }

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

    // What the put is worth if nobody exercises it right now. A test can set the boundary.
    template <class Level = OwnBoundaries>
    [[nodiscard]] OptionValue<greeks> held(const Level& level = {}) const {
        const Held parts = held_in_parts(level);
        OptionValue<greeks> result = parts.waiting;
        result.value += static_cast<double>(jet::value(parts.first));
        if constexpr (greeks) {
            result.parts = result.parts + undated(parts.first);
            result.by_date += parts.first.others[date_input];
        }
        return result;
    }

    [[nodiscard]] OptionValue<greeks> european() const {
        return european_put<greeks>(dates_, at_expiry_, terms_, option_.volatility, strike_,
                                    log_strike_);
    }

    // What the pricer decides for this put, with a bit for each period. While the spot or the
    // volatility changes, the price can only jump where one of these changes.
    struct Choices {
        bool exercised;
        std::uint32_t used;       // periods with exercise at prices that matter
        std::uint32_t certain;    // those that begin with certain exercise
        std::uint32_t rich;       // those with twice as many points
        std::size_t today;        // how many vectors the points of the first period fill
        std::uint32_t worthless;  // those that end with a dividend that may be all that is left
        bool corrected;           // whether the closed form of dividend_waiting.hpp counts
        [[nodiscard]] bool operator==(const Choices&) const = default;
    };
    [[nodiscard]] Choices choices() const {
        Choices result{
            exercised(), 0U, 0U, 0U, 0U, may_lose_all(), held_in_parts(OwnBoundaries{}).corrected};
        if (first_ < dates_.count) {
            const Placement placed = dates_.borrow > 0.0F
                                         ? placement<true>(option_, curves_, period_times())
                                         : placement<false>(option_, curves_, period_times());
            result.used = used(placed);
            result.certain = result.used & bits_of(placed.top < jet::value(curves_.beginning.p));
            result.rich = result.used & (rich_periods() | placed.demanding) & ~1U;
            result.today = (result.used & 1U) != 0U ? first_points().vectors : 0U;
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
        FirstExDate<greeks> date{dividend.ex_time, strike_, dividend.amount / spot_, {}, {}, {}};
        // The slopes are those of the start curves. A slope with the corrections would be more
        // sensitive to their errors.
        if (dates_.count > 1U) {
            const Wide left = Wide{} + (dates_.maturity - dates_.to[0]);
            date.boundary = at_place(curves_.after, 0U);
            date.level = at_place(curves_.base, 0U);
            date.slope = at_place(Vector(option_.volatility.times(late_.slope_at(left))), 0U) -
                         at_place(curves_.slope(), 1U);
        } else {
            const auto beginning = [](const auto& x) { return at_place(x, LastPoints::points); };
            const Vector after = quick_exponential(last_);
            date.boundary = beginning(after) * static_cast<float>(1.0 / strike_);
            date.level =
                beginning(quick_logarithm(Vector(after + static_cast<float>(date.dividend))));
            // The corrections stretch the start curve.
            const Vector start = option_.volatility.times(start_gaps_);
            const Scalar longer =
                beginning(Vector(option_.log_strike - last_)) * reciprocal(beginning(start));
            date.slope =
                longer *
                total(part_by_part(
                    start,
                    [&](const Wide part) {
                        return Wide(part * load_vector<Wide>(slope_at_beginning.weight.data()));
                    })) *
                (1.0F / dates_.life);
        }
        return date;
    }

   private:
    struct Held {
        OptionValue<greeks> waiting;  // if nobody exercises before the first ex-date
        DatedSpotScalar first;        // what exercise before it adds
        bool corrected;
    };
    template <class Level>
    [[nodiscard]] Held held_in_parts(const Level& level) const {
        const Premium early = premium(level);
        const SpotScalar later = early.later + near_zero();
        Held result{european(), early.first, false};
        result.waiting.value += static_cast<double>(jet::value(later));
        if constexpr (greeks) {
            result.waiting.parts = result.waiting.parts + later;
        }
        if (closed_form_ && may_exercise_after_first()) {
            result.corrected =
                correct_waiting<greeks>(result.waiting, first_ex_date(), dates_, terms_,
                                        static_cast<double>(option_.volatility.value[0]));
        }
        return result;
    }

    template <bool may_exercise>
    [[nodiscard, gnu::always_inline]] Quote<greeks> quote_if() const {
        const Quote<greeks> exercise = exercised_put<greeks>(spot_, strike_ * spot_);
        DatedSpotScalar error{};
        if (exercise_pays()) {
            const DatedScalar boundary = boundary_today();
            const bool below = jet::value(boundary) >= 0.0F;
            if (may_exercise && below) {
                return exercise;
            }
            const KnownErrorReach reach(option_.volatility.value[0], dates_.maturity);
            if (jet::value(boundary) > -reach.width) {
                const DatedScalar there = error_at(boundary);
                error = below ? as<DatedSpotScalar>(there)
                              : reach.template fade<greeks>(boundary, there);
            }
        }
        const OptionValue<greeks> waiting = held();
        if (may_exercise &&
            waiting.value - static_cast<double>(jet::value(error)) <= strike_ - 1.0) {
            return exercise;
        }
        return quote_of(terms_, spot_, static_cast<double>(option_.volatility.value[0]), waiting,
                        error);
    }

    // What `held` gets wrong at today's boundary, in units of the spot. There, it should be what
    // exercise pays.
    [[nodiscard, gnu::noinline]] DatedScalar error_at(const DatedScalar& log_boundary) const {
        const double boundary = exponential(static_cast<double>(jet::value(log_boundary)));
        SinglePut there = *this;
        there.move_to(spot_ * boundary);
        const OptionValue<greeks> held_there = there.held();
        DatedScalar error{};
        value_in(error) = static_cast<float>(boundary * (held_there.value - (there.strike_ - 1.0)));
        if constexpr (greeks) {
            const auto& others = held_there.parts.others;
            const auto volatility = static_cast<double>(option_.volatility.value[0]);
            const std::array<float, greek_inputs + 1> by{
                others[0], others[1], static_cast<float>(theta_of(terms_, volatility, held_there))};
            // The boundary moves with the inputs, too.
            const float slope = held_there.parts.spot[0] + 1.0F;
            for (std::size_t i = 0; i < by.size(); ++i) {
                error.others[i] =
                    static_cast<float>(boundary) * (by[i] + slope * log_boundary.others[i]);
            }
        }
        return error;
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
    // The periods that get twice as many points, because the strike earns much interest in them.
    [[nodiscard]] std::uint32_t rich_periods() const {
        return bits_of(jet::value(option_.rate) * (dates_.to - dates_.from) > much);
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
        const bool more = square < close * close * dates_.to[0] || (rich_periods() & 1U) != 0U;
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
        const std::uint32_t rich = rich_periods() | placed.demanding;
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
    bool closed_form_ = true;
    Scalar rise_today_;
    // See SingleCorrections.
    std::array<Vector, most_dividends> terms_of_;
    Wide gaps_by_date_;
    Wide moved_gaps_;
    Wide first_terms_by_date_;
};

}  // namespace dp::fast
