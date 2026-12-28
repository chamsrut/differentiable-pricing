#include "dp/fast/dividend_put.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>

#include "dp/fast/math.hpp"
#include "dp/fast/simd.hpp"

namespace dp::fast {
namespace {

// Everything beyond this many standard deviations is left out. That has a chance of about 1e-16.
constexpr double reach = 8.5;
constexpr double widest_panel = 3.0;  // of a polynomial of the boundary, in a log of the time
constexpr double narrowest_panel = 1e-3;
constexpr double early_panel = 0.3;
constexpr std::size_t most_panels = 200;  // of a period, before accuracy is given up
constexpr double rounding = 3e-15;  // no difference between two values gets smaller than about this
constexpr int most_value_nodes = 1024;
constexpr double per_root_two_pi = 0.39894228040143267794;

// cos(pi part / whole), from the cosine of an angle of at most pi / 2.
[[nodiscard]] double cosine_of(const int part, const int whole) {
    const int turned = part % (2 * whole);
    const int half = turned > whole ? 2 * whole - turned : turned;
    const bool negative = 2 * half > whole;
    const int quarter = negative ? whole - half : half;
    const double value = cosine(std::numbers::pi * quarter / whole);
    return negative ? -value : value;
}

[[nodiscard]] constexpr std::size_t index_of(const int value) {
    return static_cast<std::size_t>(value);
}

// A sum of Chebyshev polynomials on [low, high]. Outside, it keeps the value at the nearer end.
struct Series {
    double low{};
    double high{};
    std::vector<double> terms;

    template <class V>
    [[nodiscard]] V operator()(const V x) const {
        const V t = minimum(maximum((2.0 * x - (low + high)) / (high - low), constant<V>(-1.0)),
                            constant<V>(1.0));
        const V twice = 2.0 * t;
        V current{};
        V previous{};
        for (std::size_t term = terms.size() - 1U; term > 0U; --term) {
            const V next = twice * current - previous + terms[term];
            previous = current;
            current = next;
        }
        return t * current - previous + terms[0];
    }
};

struct Settings : DividendPutSettings {
    explicit Settings(const DividendPutSettings& settings)
        : DividendPutSettings(settings), premium(gauss_legendre(premium_points)) {
        // The roots of a Chebyshev polynomial, from the earliest time to the latest one.
        const int count = boundary_nodes;
        for (int node = 0; node < count; ++node) {
            const int part = 2 * (count - 1 - node) + 1;
            nodes.push_back(cosine_of(part, 2 * count));
            for (int term = 0; term < count; ++term) {
                const double weight = term == 0 ? 1.0 : 2.0;
                terms.push_back(weight * cosine_of(term * part, 2 * count) / count);
            }
        }
    }
    GaussLegendre premium;
    std::vector<double> nodes;  // on [-1, 1]
    std::vector<double> terms;  // of the polynomial that is 1 at one node and 0 at the others
};

struct Derivatives {  // of a value, in the log of the spot
    double value{};
    double slope{};
    double bend{};

    Derivatives& operator+=(const Derivatives& other) {
        value += other.value;
        slope += other.slope;
        bend += other.bend;
        return *this;
    }
};

struct Market {
    double rate;
    double yield;
    double volatility;
    double drift;  // of the log of the stock
};

// The value right after an ex-date. Below `boundary.low` it is a straight line in the spot.
struct ValueAfter {
    Series series;  // in the log of the spot
    double cash{1.0};
    double stock{1.0};
    const GaussLegendre* rule{};  // has enough points for this series
};

// The boundary moves faster and faster towards some times. So each part of it is a polynomial in a
// position that grows with the time: the log of the time since `origin`, or its root. Where the
// boundary passes `origin` instead, the position is straight within `scale` of it, and a log of the
// distance further away.
struct Clock {
    enum class Kind { log, root, around };
    Kind kind{};
    double origin{};
    double scale{};  // only for `around`

    template <class V>
    [[nodiscard]] V position(const V time) const {
        const V since = time - origin;
        if (kind == Kind::log) {
            return logarithm(since);
        }
        if (kind == Kind::root) {
            return square_root(since);
        }
        const V distance = maximum(since, -since) * (1.0 / scale);
        const V log = logarithm(distance + square_root(distance * distance + 1.0));
        return since > constant<V>(0.0) ? log : -log;
    }
    template <class V>
    [[nodiscard]] V time(const V position) const {
        if (kind == Kind::root) {
            return origin + position * position;
        }
        const V growth = exponential(position);
        return kind == Kind::log ? origin + growth : origin + 0.5 * scale * (growth - 1.0 / growth);
    }
    // The boundary changes little within a small part of this time.
    template <class V>
    [[nodiscard]] V pace(const V time) const {
        const V since = time - origin;
        return kind == Kind::around ? square_root(since * since + scale * scale) : since;
    }
    template <class V>
    [[nodiscard]] V time_per_position(const V time) const {
        return kind == Kind::root ? 2.0 * square_root(time - origin) : pace(time);
    }
};

// One polynomial of the boundary, and the times at which it begins and ends.
struct Panel {
    Clock clock;
    double from{};
    double to{};
    Series boundary;  // in the position of the clock

    template <class V>
    [[nodiscard]] V operator()(const V time) const {
        return boundary(clock.position(time));
    }
};

// All times in a period count what is left until its end: an ex-date, or expiry.
struct Period {
    double length{};
    double dividend{};  // at its end, or zero before expiry
    bool last{};
    double wait{};  // exercise does not pay for such a time before an ex-date, see `find_boundary`
    std::vector<Panel> panels;  // of the boundary; none if no spot that matters is exercised
    ValueAfter value;           // at its start

    [[nodiscard]] double boundary(const double left) const {
        if (panels.empty() || !(left > 0.0) || left < panels.front().from) {
            return -std::numeric_limits<double>::infinity();
        }
        std::size_t index = 0;
        while (index + 1U < panels.size() && left > panels[index].to) {
            ++index;
        }
        return panels[index](left);
    }
};

// The value of holding the option until the end of a period, a time `left` before it. The points of
// the integral are chosen for spots near one of them and serve all of those.
class Holding {
   public:
    // With `floor`, a stock that is worth less than the dividend falls to zero, and the option is
    // exercised right after the ex-date where the stock is worth next to nothing. Without it, the
    // value goes on along its straight line, even below zero.
    void prepare(const Market& market, const Period& period, const ValueAfter* const next,
                 const double left, const bool floor) {
        next_ = next;
        floor_ = floor;
        dividend_ = period.dividend;
        root_ = market.volatility * square_root(left);
        per_root_ = 1.0 / root_;
        drift_ = market.drift * left;
        discount_ = exponential(-market.rate * left);
        kept_ = exponential(-market.yield * left);
        near_ = std::numeric_limits<double>::infinity();
        if (next_ != nullptr) {
            edge_ = logarithm(exponential(next_->series.low) + dividend_);
            highest_ = logarithm(exponential(next_->series.high) + dividend_);
            cash_ = floor ? 1.0 : next_->cash;
            stock_ = floor ? 1.0 : next_->stock;
            position_.resize(next_->rule->nodes.size());
            weight_.resize(next_->rule->nodes.size());
        }
    }

    [[nodiscard]] Derivatives operator()(const double log_spot) {
        if (next_ == nullptr) {
            return european(log_spot);
        }
        if (!(std::abs(log_spot - near_) <= 0.5 * root_)) {
            place(log_spot);
        }
        const double mean = log_spot + drift_;
        Derivatives result = line(mean, log_spot, edge_, cash_ + stock_ * dividend_, stock_);
        if (floor_) {
            const Derivatives lost = line(mean, log_spot, logarithm(dividend_), dividend_, 1.0);
            result.value -= lost.value;
            result.slope -= lost.slope;
            result.bend -= lost.bend;
        }
        Vd value{};
        Vd slope{};
        Vd bend{};
        for (std::size_t point = 0; point < used_; point += lanes) {
            const Vd z = (load(&position_[point]) - mean) * per_root_;
            const Vd part = load(&weight_[point]) * exponential(-0.5 * z * z);
            value += part;
            slope += part * z;
            bend += part * (z * z - 1.0);
        }
        result += {sum(value), sum(slope) * per_root_, sum(bend) * per_root_ * per_root_};
        return result;
    }

   private:
    // A European put with a strike of 1.
    [[nodiscard]] Derivatives european(const double log_spot) const {
        const double upper = (log_spot + drift_) * per_root_ + root_;
        const double stock = kept_ * exponential(log_spot);
        const auto up = normal(-upper);
        const auto down = normal(root_ - upper);
        const double sold = stock * up.cdf;
        return {discount_ * down.cdf - sold, -sold, stock * up.pdf * per_root_ - sold};
    }

    // What is worth `cash` - `stock` times the stock wherever its log ends below `edge`.
    [[nodiscard]] Derivatives line(const double mean, const double log_spot, const double edge,
                                   const double cash, const double stock) const {
        const double z = (edge - mean) * per_root_;
        const auto paid = normal(z);
        const auto sold = normal(z - root_);
        const double money = discount_ * cash;
        const double shares = stock * kept_ * exponential(log_spot);
        const double money_density = money * paid.pdf * per_root_;
        const double shares_density = shares * sold.pdf * per_root_;
        return {money * paid.cdf - shares * sold.cdf,
                shares_density - money_density - shares * sold.cdf,
                shares_density * (2.0 + (z - root_) * per_root_) - money_density * z * per_root_ -
                    shares * sold.cdf};
    }

    void place(const double log_spot) {
        near_ = log_spot;
        const double mean = log_spot + drift_;
        const double from = std::max(edge_, mean - (reach + 0.5) * root_);
        const double to = std::min(highest_, mean + (reach + 0.5) * root_);
        used_ = to > from ? position_.size() : 0U;
        const double half = 0.5 * (to - from);
        const double middle = 0.5 * (to + from);
        const double scale = half * per_root_ * per_root_two_pi * discount_;
        for (std::size_t point = 0; point < used_; point += lanes) {
            const Vd position = middle + half * load(&next_->rule->nodes[point]);
            const Vd after = exponential(position) - dividend_;
            store(&position_[point], position);
            store(&weight_[point],
                  scale * load(&next_->rule->weights[point]) * next_->series(logarithm(after)));
        }
    }

    const ValueAfter* next_{};
    bool floor_{};
    double dividend_{};
    double root_{};
    double per_root_{};
    double drift_{};
    double discount_{};
    double kept_{};  // of a share, after the borrow cost
    double cash_{};
    double stock_{};
    double edge_{};  // below this log of the stock before the ex-date, the value is a line
    double highest_{};
    double near_{};
    std::size_t used_{};
    AlignedDoubles position_;
    AlignedDoubles weight_;
};

// What early exercise earns, as a sum over points in time. At each point, the stock is below the
// boundary with a normal probability.
class Premium {
   public:
    void clear(const Market& market) {
        market_ = market;
        for (AlignedDoubles* const column : columns()) {
            column->clear();
        }
    }

    // Points for exercise during a panel, as seen from the time `now` in it or after it.
    //
    // The integrand is a smooth function of the position. But it has a kink at `now`. So the part
    // of the panel that is close to it uses the root of the time in between. There the integrand
    // can change fast, and the pieces get shorter until they are `finest` long.
    template <class Boundary>
    void add(const GaussLegendre& rule, const Panel& panel, const Boundary& boundary,
             const double now, const double finest) {
        const auto [clock, from, end, unused] = panel;
        const double to = std::min(end, now);
        const double split = std::clamp(now - 0.5 * clock.pace(now), from, to);
        if (from < split) {
            const double low = clock.position(from);
            const double high = clock.position(split);
            const double half = 0.5 * (high - low);
            const double middle = 0.5 * (high + low);
            for (std::size_t point = 0; point < rule.nodes.size(); point += lanes) {
                const Vd time = clock.time(middle + half * load(&rule.nodes[point]));
                put(boundary, time, now - time,
                    half * load(&rule.weights[point]) * clock.time_per_position(time));
            }
        }
        if (to <= split) {
            return;
        }
        const double first = square_root(now - to);
        double last = square_root(now - split);
        while (last > first) {
            const double third = last / 3.0;
            const double next = third > first && third > finest ? third : first;
            const double half = 0.5 * (last - next);
            const double middle = 0.5 * (last + next);
            for (std::size_t point = 0; point < rule.nodes.size(); point += lanes) {
                const Vd root = middle + half * load(&rule.nodes[point]);
                const Vd lag = root * root;
                put(boundary, now - lag, lag, 2.0 * half * load(&rule.weights[point]) * root);
            }
            last = next;
        }
    }

    [[nodiscard]] Derivatives operator()(const double log_spot) const {
        const double spot = exponential(log_spot);
        Vd value{};
        Vd slope{};
        Vd bend{};
        for (std::size_t point = 0; point < per_root_.size(); point += lanes) {
            const Vd per_root = load(&per_root_[point]);
            const Vd z = log_spot * per_root + load(&shift_[point]);
            const auto below = normal(Vd{} - z);
            const Vd interest = load(&interest_[point]);
            const Vd density = interest * below.pdf * per_root;
            value += interest * below.cdf;
            slope -= density;
            bend += density * z * per_root;
            if (market_.yield > 0.0) {
                const Vd higher = z + load(&root_[point]);
                const auto stock = normal(Vd{} - higher);
                const Vd cost = load(&cost_[point]) * spot;
                const Vd cost_density = cost * stock.pdf * per_root;
                value -= cost * stock.cdf;
                slope += cost_density - cost * stock.cdf;
                bend += cost_density * (2.0 - higher * per_root) - cost * stock.cdf;
            }
        }
        return {sum(value), sum(slope), sum(bend)};
    }

    // The same without `bend`, for a boundary that is a sum of columns times `heights`. Also adds
    // the reaction to each height to `reaction`.
    [[nodiscard]] Derivatives with(const double log_spot,
                                   const std::vector<AlignedDoubles>& columns,
                                   const std::vector<double>& heights,
                                   double* const reaction) const {
        const double spot = exponential(log_spot);
        Vd value{};
        Vd slope{};
        std::array<Vd, 32> sums{};
        for (std::size_t point = 0; point < per_root_.size(); point += lanes) {
            Vd boundary{};
            for (std::size_t column = 0; column < columns.size(); ++column) {
                boundary += heights[column] * load(&columns[column][point]);
            }
            const Vd per_root = load(&per_root_[point]);
            const Vd z = (log_spot - boundary) * per_root + load(&shift_[point]);
            const auto below = normal(Vd{} - z);
            const Vd interest = load(&interest_[point]);
            Vd density = interest * below.pdf * per_root;
            value += interest * below.cdf;
            if (market_.yield > 0.0) {
                const auto stock = normal(Vd{} - z - load(&root_[point]));
                const Vd cost = load(&cost_[point]) * spot;
                density -= cost * stock.pdf * per_root;
                value -= cost * stock.cdf;
                slope -= cost * stock.cdf;
            }
            slope -= density;
            for (std::size_t column = 0; column < columns.size(); ++column) {
                sums[column] += density * load(&columns[column][point]);
            }
        }
        for (std::size_t column = 0; column < columns.size(); ++column) {
            reaction[column] += sum(sums[column]);
        }
        return {sum(value), sum(slope), 0.0};
    }

    [[nodiscard]] const AlignedDoubles& times() const { return time_; }

   private:
    template <class Boundary>
    void put(const Boundary& boundary, const Vd time, const Vd lag, const Vd weight) {
        const std::size_t place = per_root_.size();
        for (AlignedDoubles* const column : columns()) {
            column->resize(place + lanes);
        }
        const Vd root = market_.volatility * square_root(lag);
        const Vd per_root = 1.0 / root;
        store(&time_[place], time);
        store(&root_[place], root);
        store(&per_root_[place], per_root);
        store(&shift_[place], (market_.drift * lag - boundary(time)) * per_root);
        store(&interest_[place], weight * market_.rate * exponential(-market_.rate * lag));
        store(&cost_[place], weight * market_.yield * exponential(-market_.yield * lag));
    }

    [[nodiscard]] std::array<AlignedDoubles*, 6> columns() {
        return {&per_root_, &root_, &shift_, &interest_, &cost_, &time_};
    }

    Market market_{};
    AlignedDoubles per_root_;  // one over the standard deviation of the log of the stock
    AlignedDoubles root_;      // that standard deviation
    AlignedDoubles shift_;     // from drift and boundary, in standard deviations
    AlignedDoubles interest_;
    AlignedDoubles cost_;
    AlignedDoubles time_;
};

// The first instants of a range of times. They are so short that exercise in them earns next to
// nothing. So a rough boundary will do: it goes from `start` to where the first real panel begins,
// like the root of the time, or it is there at once.
struct Early {
    Panel panel;  // its boundary is not known yet
    double start{};
    bool grows{};

    template <class V>
    [[nodiscard]] V share(const V time) const {
        return grows ? square_root((time - panel.from) * (1.0 / (panel.to - panel.from)))
                     : constant<V>(1.0);
    }
    void finish(const double end) {
        const double middle = grows ? 0.5 * (start + end) : end;
        panel.boundary = {0.0, square_root(panel.to - panel.from), {middle, end - middle}};
    }
};

// One time in a period at which the boundary is wanted, with everything that does not depend on it.
struct Moment {
    double left{};
    double position{};
    double highest{};  // log of the spot at which waiting for the end of the period is just as good
    Holding holding;
    Premium before;                       // exercise during the finished panels
    Premium own;                          // and during this one, whose boundary is not known yet
    std::vector<AlignedDoubles> columns;  // for `own`: the polynomial of each node at each point
};

// Solves rows of `count` numbers and a right-hand side, and leaves the solution in the latter.
void eliminate(std::vector<double>& rows, const std::size_t count) {
    const std::size_t width = count + 1U;
    for (std::size_t pivot = 0; pivot < count; ++pivot) {
        std::size_t best = pivot;
        for (std::size_t row = pivot + 1U; row < count; ++row) {
            if (std::abs(rows[row * width + pivot]) > std::abs(rows[best * width + pivot])) {
                best = row;
            }
        }
        std::swap_ranges(rows.begin() + static_cast<std::ptrdiff_t>(pivot * width),
                         rows.begin() + static_cast<std::ptrdiff_t>((pivot + 1U) * width),
                         rows.begin() + static_cast<std::ptrdiff_t>(best * width));
        const double inverse = 1.0 / rows[pivot * width + pivot];
        for (std::size_t column = pivot; column < width; ++column) {
            rows[pivot * width + column] *= inverse;
        }
        for (std::size_t row = 0; row < count; ++row) {
            const double factor = rows[row * width + pivot];
            if (row == pivot || factor == 0.0) {
                continue;
            }
            for (std::size_t column = pivot; column < width; ++column) {
                rows[row * width + column] -= factor * rows[pivot * width + column];
            }
        }
    }
}

void validate(const DividendProblem& problem, const DividendPutSettings& settings) {
    const auto& [rate, yield, volatility, maturity, dividends] = problem;
    if (!std::isfinite(rate + yield + volatility + maturity)) {
        throw std::invalid_argument("a problem holds a number that is not finite");
    }
    if (!(rate > 0.0 && yield >= 0.0 && volatility > 0.0 && maturity > 0.0)) {
        throw std::invalid_argument(
            "rate, volatility, and maturity must be positive, and the yield not negative");
    }
    double previous = 0.0;
    for (const dp::CashDividend& dividend : dividends) {
        if (!(dividend.amount > 0.0 && std::isfinite(dividend.amount) &&
              dividend.ex_time > previous && dividend.ex_time < maturity)) {
            throw std::invalid_argument(
                "dividends must be positive, sorted, and paid before expiry");
        }
        previous = dividend.ex_time;
    }
    if (settings.boundary_nodes < 4 || settings.boundary_nodes > 32 || settings.value_nodes < 16 ||
        settings.value_nodes > most_value_nodes || settings.premium_points < 8 ||
        settings.premium_points % 8 != 0 || !(settings.tolerance > 0.0)) {
        throw std::invalid_argument("invalid settings of the solver for puts with dividends");
    }
}

}  // namespace

struct DividendPut::Solution {
    Solution(const DividendProblem& problem, const DividendPutSettings& chosen)
        : market{problem.rate, problem.yield, problem.volatility,
                 problem.rate - problem.yield - 0.5 * problem.volatility * problem.volatility},
          settings(chosen),
          maturity(problem.maturity),
          floor(may_fall_to_zero(problem.dividends)),
          lowest(floor ? logarithm(1e-6) : logarithm(lowest_spot) - spread(problem.maturity)),
          finest(square_root(0.1 * chosen.tolerance / problem.rate)) {
        const std::size_t count = problem.dividends.size();
        periods.resize(count + 1U);
        for (std::size_t index = 0; index <= count; ++index) {
            Period& period = periods[index];
            starts.push_back(index == 0U ? 0.0 : problem.dividends[index - 1U].ex_time);
            period.last = index == count;
            period.dividend = period.last ? 0.0 : problem.dividends[index].amount;
            const double end = period.last ? maturity : problem.dividends[index].ex_time;
            period.length = end - starts[index];
        }
        for (std::size_t index = count + 1U; index-- > 0U;) {
            find_boundary(index);
            if (index > 0U) {
                find_value(index);
            }
        }
        moments.clear();
    }

    [[nodiscard]] Values at(const double spot) const {
        const Period& period = periods.front();
        const double log_spot = logarithm(spot);
        const double boundary = period.boundary(period.length);
        if (log_spot <= boundary) {
            return {1.0 - spot, -1.0, 0.0, 0.0};
        }
        Holding holding;
        holding.prepare(market, period, after(0U), period.length, floor);
        // Close to the boundary, gamma comes from exercise within a very short time.
        const double distance = (log_spot - boundary) / market.volatility;
        Premium premium;
        premium.clear(market);
        add_finished(premium, period, period.length, std::clamp(0.1 * distance, 1e-7, finest));
        Derivatives total = holding(log_spot);
        total += premium(log_spot);
        const double curvature = total.bend - total.slope;
        return {total.value, total.slope / spot, curvature / (spot * spot),
                market.rate * total.value - (market.rate - market.yield) * total.slope -
                    0.5 * market.volatility * market.volatility * curvature};
    }

    Market market;
    Settings settings;
    double maturity;
    bool floor;     // whether the stock may well fall to zero
    double lowest;  // log of the lowest spot that matters
    double finest;  // shortest piece of an integral over time that matters
    double mismatch{};
    std::vector<double> starts;
    std::vector<Period> periods;

   private:
    // How far the log of the stock can move in a time, apart from what is too unlikely to matter.
    [[nodiscard]] double spread(const double time) const {
        return reach * market.volatility * square_root(time) + std::abs(market.drift) * time;
    }

    // Whether the chance that the stock falls to zero can change a price by more than rounding.
    //
    // That happens when all dividends, each divided by what the stock would be worth without any,
    // add up to one. So for any power, the chance is at most the mean of this power of the sum.
    [[nodiscard]] bool may_fall_to_zero(const std::vector<dp::CashDividend>& dividends) const {
        double chance = 1.0;
        double all = 0.0;
        for (const dp::CashDividend& dividend : dividends) {
            all += dividend.amount;
        }
        for (double power = 1.0; power < 1e4; power *= 1.25) {
            const double growth =
                0.5 * power * market.volatility * market.volatility - market.drift;
            double sum = 0.0;
            for (const dp::CashDividend& dividend : dividends) {
                sum += dividend.amount / lowest_spot * exponential(growth * dividend.ex_time);
            }
            if (!(sum > 0.0 && sum < 1.0)) {
                break;
            }
            chance = std::min(chance, exponential(power * logarithm(sum)));
        }
        return all * chance > 1e-3 * settings.tolerance;
    }

    [[nodiscard]] const ValueAfter* after(const std::size_t index) const {
        return periods[index].last ? nullptr : &periods[index + 1U].value;
    }

    // Exercise during the panels that are finished, as seen from the time `now`.
    void add_finished(Premium& premium, const Period& period, const double now,
                      const double shortest) const {
        for (const Panel& panel : period.panels) {
            premium.add(settings.premium, panel, panel, now, shortest);
        }
    }

    void find_boundary(const std::size_t index) {
        Period& period = periods[index];
        const auto [rate, yield, volatility, drift] = market;
        const double length = period.length;
        if (period.last) {
            // At expiry, the boundary is the strike, or the spot at which borrow cost and interest
            // are equal. A stock near it earns nearly as much as the strike, so the first instants
            // may be longer. Any shorter, rounding would matter.
            const double little = 10.0 * settings.tolerance;
            const double net = std::max(rate - yield, 1e-3 * rate);
            double first = std::min(little / net, 1e-4 * length);
            if (yield > 0.0) {
                first = std::min(first,
                                 exponential(2.0 / 3.0 * logarithm(little / (yield * volatility))));
            }
            Early early{{{Clock::Kind::root}, 0.0, first, {}},
                        yield > rate ? logarithm(rate / yield) : 0.0,
                        true};
            below = 0.8 * volatility * square_root(first);
            march(period, nullptr, {Clock::Kind::log}, first, length, 0.0, &early);
            return;
        }

        // While less interest than the dividend is left to earn, exercise only pays for a stock
        // that may well be worth less than the dividend at the ex-date. If waiting for the later
        // dividends pays too, that time is longer.
        const ValueAfter* const next = after(index);
        const double all = logarithm(next->cash + next->stock * period.dividend) / rate;
        const double wait = std::max(all, logarithm(1.0 + period.dividend) / rate);
        const double instant = std::min(10.0 * settings.tolerance / rate, 1e-4 * wait);
        period.wait = wait;
        below = 0.0;
        if (floor) {
            pass(period, next, instant);
            return;
        }

        // From then on, it pays for every spot below a boundary.
        double first = wait + instant;
        double counted = 0.0;
        if (yield > 0.0) {
            // With a borrow cost, that boundary rises from zero. It matters from the time on when
            // it reaches the lowest spot that does. There, the value of waiting is a straight line.
            // Two panels before that time make up for the exercise that is left out.
            double time = 0.0;
            for (int step = 0; step < 8; ++step) {
                const double kept = next->stock * exponential(-yield * (all + time));
                const double interest = exponential(lowest) * (1.0 - kept);
                time = interest < 1.0 ? -logarithm(1.0 - interest) / rate
                                      : std::numeric_limits<double>::infinity();
            }
            if (all + time > first) {
                counted = all + time;
                first = std::max(first, all + time * exponential(-2.0 * early_panel));
            }
        }
        if (std::max(first, counted) < length) {
            Early early{{{Clock::Kind::root, wait}, wait, first, {}}, 0.0, false};
            march(period, next, {Clock::Kind::log, wait}, first, length, counted,
                  counted > 0.0 ? nullptr : &early);
        }
    }

    // The boundary of a period when the stock may well fall to zero. Then waiting may not even save
    // the dividend, and there is a boundary at all times. At first it is the interest that is left
    // to earn. The less such low spots matter, the faster the boundary moves when that interest
    // passes the dividend.
    void pass(Period& period, const ValueAfter* const next, const double instant) {
        const double length = period.length;
        const double wait = period.wait;
        const double half = std::min(0.5 * wait, length);
        const double counted = -logarithm(1.0 - exponential(lowest)) / market.rate;
        if (counted < half) {
            march(period, next, {Clock::Kind::log}, counted * exponential(-2.0 * early_panel), half,
                  counted, nullptr);
        }
        if (!(half < length)) {
            return;
        }
        Holding holding;
        holding.prepare(market, period, next, std::min(wait, length), true);
        const double spot = equal(holding, 0.0, 0.5 * lowest);
        const double floored = holding(spot).value;
        holding.prepare(market, period, next, std::min(wait, length), false);
        const double scale = (floored - holding(spot).value) / -market.rate;
        if (scale > instant) {
            march(period, next, {Clock::Kind::around, wait, scale}, half, length, 0.0, nullptr);
            return;
        }
        const Clock clock{Clock::Kind::around, wait, instant};
        march(period, next, clock, half, std::min(wait - instant, length), 0.0, nullptr);
        if (wait + instant < length) {
            below = 0.0;
            Early early{{{Clock::Kind::root, wait - instant}, wait - instant, wait + instant, {}},
                        0.0,
                        false};
            march(period, next, clock, wait + instant, length, 0.0, &early);
        }
    }

    // Adds panels of the boundary from one time to another. Their errors count from `counted` on.
    void march(Period& period, const ValueAfter* const next, const Clock& clock, const double from,
               const double to, const double counted, Early* early) {
        double lower = clock.position(from);
        const double end = clock.position(to);
        const double first = counted > from ? clock.position(counted) : lower;
        const std::size_t most = period.panels.size() + most_panels;
        double width = widest_panel;
        while (lower < end) {
            const bool counts = lower > first - 1e-6;
            const bool patient = period.panels.size() < most;
            const double wanted = counts ? width : early_panel;
            const double upper = lower + 1.1 * wanted > end ? end : lower + wanted;
            Panel panel{clock, clock.time(lower), clock.time(upper), {lower, upper, {}}};
            double after_this = below;
            const double error = fit(period, next, early, panel, after_this);
            const double change =
                0.8 * exponential(logarithm(settings.tolerance / std::max(error, 1e-300)) /
                                  settings.boundary_nodes);
            if (counts && patient && !(error <= settings.tolerance) &&
                upper - lower > narrowest_panel) {
                width = (upper - lower) * std::clamp(std::isfinite(error) ? change : 0.0, 0.2, 0.7);
                continue;
            }
            if (early != nullptr) {
                early->finish(panel(panel.from));
                period.panels.push_back(early->panel);
                early = nullptr;
            }
            period.panels.push_back(panel);
            below = after_this;
            if (counts) {
                // Exercise during a panel is worth at most the interest on the strike.
                const double interest = market.rate * (panel.to - panel.from);
                mismatch = std::max(mismatch, std::min(error, interest));
                width = patient && std::isfinite(error)
                            ? std::clamp((upper - lower) * std::clamp(change, 0.7, 2.0),
                                         narrowest_panel, widest_panel)
                            : widest_panel;
            }
            lower = upper;
        }
    }

    // The log of the spot at which waiting for the end of the period is worth as much as exercise.
    [[nodiscard]] double equal(Holding& holding, const double top, const double guess) const {
        double low = -std::numeric_limits<double>::infinity();
        double high = top;
        double here = guess < top ? guess : top - 1e-6;
        for (int step = 0; step < 100; ++step) {
            const Derivatives held = holding(here);
            const double spot = exponential(here);
            const double excess = held.value - (1.0 - spot);
            const double slope = held.slope + spot;
            (excess < 0.0 ? low : high) = here;
            double next = here - excess / slope;
            if (!(next > low && next < high)) {
                next = std::isfinite(low) ? 0.5 * (low + high) : here - 0.5 * std::abs(here) - 0.1;
            }
            const double change = std::abs(next - here);
            here = next;
            if (change < 1e-12) {
                break;
            }
        }
        return here;
    }

    // Finds the boundary during a panel, and returns by how much the value and the exercise value
    // differ between the nodes. `distance` is where the search starts, below the highest possible
    // boundary.
    [[nodiscard]] double fit(const Period& period, const ValueAfter* const next,
                             const Early* const early, Panel& panel, double& distance) {
        const std::size_t count = settings.nodes.size();
        const double lower = panel.boundary.low;
        const double upper = panel.boundary.high;
        const std::array<std::size_t, 3> gaps{0U, count / 2U - 1U, count - 2U};
        const double top =
            period.last && market.yield > market.rate ? logarithm(market.rate / market.yield) : 0.0;
        moments.resize(count + gaps.size());
        double guess = top;
        if (early == nullptr && !period.panels.empty()) {
            guess = period.panels.back()(period.panels.back().to) + distance;
        }
        for (std::size_t place = 0; place < moments.size(); ++place) {
            Moment& moment = moments[place];
            const auto& nodes = settings.nodes;
            const double node =
                place < count
                    ? nodes[place]
                    : 0.5 * (nodes[gaps[place - count]] + nodes[gaps[place - count] + 1U]);
            moment.position = 0.5 * (lower + upper) + 0.5 * (upper - lower) * node;
            moment.left = panel.clock.time(moment.position);
            moment.holding.prepare(market, period, next, moment.left, floor);
            if (place < count) {
                moment.highest = guess = equal(moment.holding, top, guess);
            }
        }
        for (std::size_t place = 0; place < moments.size(); ++place) {
            // Where the boundary moves fast, exercise only matters within a short time.
            const std::size_t left =
                place < count ? std::min(place, count - 2U) : gaps[place - count];
            const double speed = std::abs(moments[left + 1U].highest - moments[left].highest) /
                                 (moments[left + 1U].position - moments[left].position);
            prepare(moments[place], period, early, panel,
                    std::max(finest, 2.0 * market.volatility *
                                         panel.clock.time_per_position(moments[place].left) /
                                         std::max(speed, 1e-9)));
        }

        // The distance to the highest possible boundary grows about like the root of the time.
        const auto expected = [&](const Moment& moment) {
            const auto& [kind, origin, scale] = panel.clock;
            const double growth = kind == Clock::Kind::log
                                      ? square_root((moment.left - origin) / (panel.from - origin))
                                      : 1.0;
            return moment.highest - distance * growth;
        };
        std::vector<double> heights(count);
        for (std::size_t node = 0; node < count; ++node) {
            heights[node] = expected(moments[node]);
        }
        const std::size_t row = count + 1U;
        std::vector<double> rows(count * row);
        bool solved = false;
        for (int step = 0; step < 40 && !solved; ++step) {
            std::fill(rows.begin(), rows.end(), 0.0);
            double left = 0.0;
            for (std::size_t node = 0; node < count; ++node) {
                const Derivatives excess =
                    difference(moments[node], heights[node], heights, &rows[node * row]);
                left = std::max(left, std::abs(excess.value));
                rows[node * row + node] += excess.slope;
                rows[node * row + count] = -excess.value;
            }
            eliminate(rows, count);
            // No step is longer than half a standard deviation of the stock until the ex-date.
            double largest = 0.0;
            for (std::size_t node = 0; node < count; ++node) {
                const double limit = 0.5 * market.volatility * square_root(moments[node].left);
                largest = std::max(largest, std::abs(rows[node * row + count]) / limit);
            }
            const double damping = largest > 1.0 ? 1.0 / largest : 1.0;
            double moved = 0.0;
            for (std::size_t node = 0; node < count; ++node) {
                const double height = std::min(heights[node] + damping * rows[node * row + count],
                                               moments[node].highest);
                moved = std::max(moved, std::abs(height - heights[node]));
                heights[node] = height;
            }
            if (!std::isfinite(largest)) {
                break;
            }
            solved = moved < 1e-8 || left < rounding;
        }
        if (!solved) {  // the panel gets shorter, or the boundary stays at its last guess
            for (std::size_t node = 0; node < count; ++node) {
                heights[node] = expected(moments[node]);
            }
        }

        panel.boundary.terms.assign(count, 0.0);
        for (std::size_t node = 0; node < count; ++node) {
            for (std::size_t term = 0; term < count; ++term) {
                panel.boundary.terms[term] += heights[node] * settings.terms[node * count + term];
            }
        }
        if (!solved) {
            return std::numeric_limits<double>::infinity();
        }
        distance = moments[count - 1U].highest - heights[count - 1U];
        double worst = 0.0;
        for (std::size_t place = count; place < moments.size(); ++place) {
            std::fill(rows.begin(), rows.end(), 0.0);
            const double height = panel.boundary(moments[place].position);
            const double off =
                std::abs(difference(moments[place], height, heights, rows.data()).value);
            worst = std::max(worst, std::isfinite(off) ? off : 1.0);
        }
        return worst;
    }

    // Everything in the equation of the boundary at one time that does not depend on it.
    void prepare(Moment& moment, const Period& period, const Early* const early, const Panel& panel,
                 const double shortest) const {
        const std::size_t count = settings.nodes.size();
        moment.before.clear(market);
        add_finished(moment.before, period, moment.left, shortest);
        moment.own.clear(market);
        if (early != nullptr) {
            const auto fixed = [&](const Vd time) {
                return early->start * (1.0 - early->share(time));
            };
            moment.own.add(settings.premium, early->panel, fixed, moment.left, shortest);
        }
        const AlignedDoubles& times = moment.own.times();
        const std::size_t instants = times.size();
        moment.own.add(settings.premium, panel, [](Vd) { return Vd{}; }, moment.left, shortest);
        moment.columns.resize(count);
        for (AlignedDoubles& column : moment.columns) {
            column.resize(times.size());
        }
        const double middle = 0.5 * (panel.boundary.low + panel.boundary.high);
        const double per_half = 2.0 / (panel.boundary.high - panel.boundary.low);
        for (std::size_t point = 0; point < times.size(); point += lanes) {
            const Vd time = load(&times[point]);
            Vd t = constant<Vd>(-1.0);
            Vd share = constant<Vd>(1.0);
            if (point < instants) {
                share = early->share(time);
            } else {
                t = (panel.clock.position(time) - middle) * per_half;
            }
            std::array<Vd, 32> polynomials{};
            polynomials[0] = constant<Vd>(1.0);
            polynomials[1] = t;
            for (std::size_t term = 2; term < count; ++term) {
                polynomials[term] = 2.0 * t * polynomials[term - 1U] - polynomials[term - 2U];
            }
            for (std::size_t node = 0; node < count; ++node) {
                Vd height{};
                for (std::size_t term = 0; term < count; ++term) {
                    height += settings.terms[node * count + term] * polynomials[term];
                }
                store(&moment.columns[node][point], share * height);
            }
        }
    }

    // Value less exercise value at one time, for a boundary with these heights at the nodes.
    [[nodiscard]] static Derivatives difference(Moment& moment, const double log_spot,
                                                const std::vector<double>& heights,
                                                double* const reaction) {
        const double spot = exponential(log_spot);
        Derivatives total = moment.holding(log_spot);
        total += moment.before(log_spot);
        total += moment.own.with(log_spot, moment.columns, heights, reaction);
        return {total.value - (1.0 - spot), total.slope + spot, 0.0};
    }

    // Stores the value at the start of a period.
    void find_value(const std::size_t index) {
        Period& period = periods[index];
        const ValueAfter* const next = after(index);
        ValueAfter& value = period.value;
        const double left = maturity - starts[index];
        double paid = 0.0;
        for (std::size_t later = index; later < periods.size(); ++later) {
            paid += periods[later].dividend;
        }
        // Above `high`, the option is nearly worthless, or no spot that matters gets there.
        const double high = std::min(logarithm(1.0 + paid) + spread(left),
                                     logarithm(highest_spot) + spread(starts[index]));
        const bool never = period.panels.empty();
        double low = lowest;
        if (!never) {
            low = period.boundary(period.length);
        } else if (!floor) {
            low = (period.last ? 0.0 : next->series.low) - spread(period.length);
        }
        if (floor && !period.last ? period.length < period.wait : never) {
            const double cash = period.last ? 1.0 : next->cash + next->stock * period.dividend;
            value.cash = cash * exponential(-market.rate * period.length);
            value.stock =
                (period.last ? 1.0 : next->stock) * exponential(-market.yield * period.length);
        }

        Holding holding;
        holding.prepare(market, period, next, period.length, floor);
        Premium premium;
        premium.clear(market);
        add_finished(premium, period, period.length, finest);
        const auto worth = [&](const int part, const int whole) {
            const double log_spot =
                0.5 * (low + high) + 0.5 * (high - low) * cosine_of(part, whole);
            return holding(log_spot).value + premium(log_spot).value;
        };
        // The points of a Chebyshev series with twice as many terms contain the old ones.
        int whole = settings.value_nodes;
        std::vector<double> values;
        for (int part = 0; part <= whole; ++part) {
            values.push_back(worth(part, whole));
        }
        const double enough = 0.1 * settings.tolerance;
        while (true) {
            value.series = {low, high, chebyshev_terms(values)};
            const auto& terms = value.series.terms;
            double rest = 0.0;
            for (std::size_t term = terms.size() - 4U; term < terms.size(); ++term) {
                rest = std::max(rest, std::abs(terms[term]));
            }
            if (rest <= enough || whole >= most_value_nodes) {
                mismatch = std::max(mismatch, rest);
                break;
            }
            std::vector<double> more;
            for (int part = 0; part < whole; ++part) {
                more.push_back(values[index_of(part)]);
                more.push_back(worth(2 * part + 1, 2 * whole));
            }
            more.push_back(values.back());
            values = std::move(more);
            whole *= 2;
        }
        auto& terms = value.series.terms;
        while (terms.size() > 16U && std::abs(terms.back()) < 0.01 * enough) {
            terms.pop_back();
        }
        const int points = std::max(48, static_cast<int>((terms.size() / 2U + 15U) / 16U * 16U));
        value.rule = &rules.try_emplace(points, gauss_legendre(points)).first->second;
    }

    // From values at cos(pi i / n), for i from 0 to n.
    [[nodiscard]] static std::vector<double> chebyshev_terms(const std::vector<double>& values) {
        const int whole = static_cast<int>(values.size()) - 1;
        std::vector<double> cosines;
        for (int part = 0; part < 2 * whole; ++part) {
            cosines.push_back(cosine_of(part, whole));
        }
        std::vector<double> terms(values.size());
        for (int term = 0; term <= whole; ++term) {
            double total = 0.5 * (values.front() + (term % 2 == 0 ? 1.0 : -1.0) * values.back());
            int angle = 0;
            for (int part = 1; part < whole; ++part) {
                angle += term;
                angle = angle >= 2 * whole ? angle - 2 * whole : angle;
                total += values[index_of(part)] * cosines[index_of(angle)];
            }
            terms[index_of(term)] = (term == 0 || term == whole ? 1.0 : 2.0) * total / whole;
        }
        return terms;
    }

    double below{};                      // see `fit`
    std::vector<Moment> moments;         // memory for `fit`
    std::map<int, GaussLegendre> rules;  // by the number of points
};

DividendPut::DividendPut(const DividendProblem& problem, const DividendPutSettings& settings) {
    validate(problem, settings);
    solution_ = std::make_shared<const Solution>(problem, settings);
}

DividendPut::Values DividendPut::at(const double spot) const {
    if (!(spot >= lowest_spot && spot <= highest_spot)) {
        throw std::invalid_argument("the spot is outside the range of the solver");
    }
    return solution_->at(spot);
}

bool DividendPut::exercised(const double spot) const {
    const Period& now = solution_->periods.front();
    return logarithm(spot) <= now.boundary(now.length);
}

double DividendPut::log_boundary(const std::size_t period, const double left) const {
    return solution_->periods.at(period).boundary(left);
}

double DividendPut::mismatch() const { return solution_->mismatch; }

std::size_t DividendPut::size() const {
    std::size_t total = 0;
    for (const Period& period : solution_->periods) {
        total += period.panels.size();
    }
    return total;
}

std::vector<AllGreeks> dividend_put_greeks(const DividendProblem& problem,
                                           const std::span<const double> spots,
                                           const DividendPutSettings& settings) {
    // The solutions are so accurate that these shifts can be small. Larger ones would blur the
    // Greeks next to the exercise boundary.
    const double volatility_shift = 3e-4 * problem.volatility;
    const double rate_shift = std::min(1e-5, 1e-2 * problem.rate);
    const auto solve = [&](const double volatility, const double rate) {
        DividendProblem shifted = problem;
        shifted.volatility += volatility;
        shifted.rate += rate;
        DividendPut solution(shifted, settings);
        if (!solution.converged()) {
            throw std::runtime_error("a put with cash dividends could not be priced accurately");
        }
        return solution;
    };
    const DividendPut here = solve(0.0, 0.0);
    const DividendPut more_volatile = solve(volatility_shift, 0.0);
    const DividendPut less_volatile = solve(-volatility_shift, 0.0);
    const DividendPut higher_rate = solve(0.0, rate_shift);
    const DividendPut lower_rate = solve(0.0, -rate_shift);
    // A side on which the put would be exercised is left out.
    const auto slope = [&](const DividendPut& more, const DividendPut& less, const double spot,
                           const double shift) {
        const bool above = !more.exercised(spot);
        const bool below = !less.exercised(spot);
        if (here.exercised(spot) || (!above && !below)) {
            return 0.0;
        }
        const double high = (above ? more : here).at(spot).price;
        const double low = (below ? less : here).at(spot).price;
        return (high - low) / (above && below ? 2.0 * shift : shift);
    };
    std::vector<AllGreeks> results;
    for (const double spot : spots) {
        const auto [price, delta, gamma, theta] = here.at(spot);
        results.push_back({price, delta, gamma,
                           slope(more_volatile, less_volatile, spot, volatility_shift), theta,
                           slope(higher_rate, lower_rate, spot, rate_shift)});
    }
    return results;
}

}  // namespace dp::fast
