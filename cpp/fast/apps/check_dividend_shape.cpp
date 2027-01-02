// How prices move with the spot and the volatility, and what happens where the pricer changes its
// way of computing (gate 6 of task 10C).
//
//     dp_check_dividend_shape MODEL [lines|switches|edges|borders] < settings > results
//
// scripts/measure_american_dividend_network.py runs this program and judges the results. MODEL is a
// folder that dividend_model.hpp describes. Without the name of a part, all of them run. Standard
// input holds the settings, one per line: those that dividend_rows.hpp reads, and those of
// `Settings` below. Each line of the output is a JSON object with the results of one test. All
// amounts are relative to the spot. Runs on every core.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/call_steps.hpp"
#include "../src/dividend_model.hpp"
#include "../src/dividend_option.hpp"
#include "../src/dividend_pricer.hpp"
#include "dividend_rows.hpp"
#include "parallel.hpp"
#include "price_lines.hpp"

namespace {

using dp::OptionType;
using dp::fast::DividendOptionPricer;
using dp::fast::DividendProblem;
using dp::fast::ExpiryTerms;

struct Settings {
    std::size_t spot_points;  // on each line in the spot
    std::size_t points_near;  // and so many more near today's boundary
    double near;              // up to so many standard deviations away
    double volatility_step;   // on each line in the volatility
    double visible_vega;      // relative to the spot. Above it, every step has to raise a price
    std::size_t switches;     // options at each kind of switch
    std::size_t most_rows;    // in which the program looks for them
    std::size_t edges;        // options at each edge of the range
    std::size_t steps;        // on each side of a switch
    double step;              // in the volatility, or in the log of the spot
    double limit;             // for every violation
};

struct Option {
    OptionType type;
    DividendProblem problem;
    double spot;

    [[nodiscard]] ExpiryTerms terms() const {
        return {problem.rate, problem.yield, problem.maturity, problem.dividends};
    }
};

// --- Results -------------------------------------------------------------------------------------

// Amounts, and the option with the largest one.
class Amounts {
   public:
    void add(const double amount, const double limit, const Option& option) {
        ++count_;
        // A price that keeps a rule with room to spare has a negative amount. That is no violation.
        const double broken = std::max(amount, 0.0);
        squares_ += broken * broken;
        above_ += amount <= limit ? 0U : 1U;  // also if it is not a number
        if (count_ == 1U || !(amount <= largest_)) {
            largest_ = amount;
            option_ = option;
        }
    }
    void add(const Amounts& other) {
        if (other.count_ > 0U && (count_ == 0U || !(other.largest_ <= largest_))) {
            largest_ = other.largest_;
            option_ = other.option_;
        }
        count_ += other.count_;
        above_ += other.above_;
        squares_ += other.squares_;
    }
    [[nodiscard]] std::size_t count() const { return count_; }
    [[nodiscard]] std::string json() const {
        std::vector<double> row;
        if (count_ > 0U) {
            const DividendProblem& problem = option_.problem;
            row = {problem.rate, problem.yield, problem.volatility, problem.maturity, option_.spot};
            for (const auto [date, amount] : problem.dividends) {
                row.insert(row.end(), {date, amount});
            }
        }
        const double count = static_cast<double>(count_);
        // Here: rate, yield, volatility, maturity, spot, and the dividends.
        return "{\"count\": " + std::to_string(count_) +
               ", \"above_limit\": " + std::to_string(above_) + ", \"rmse_and_largest\": " +
               numbers({count_ > 0U ? std::sqrt(squares_ / count) : 0.0,
                        count_ > 0U ? largest_ : 0.0}) +
               ", \"largest_at\": " + numbers(row) + "}";
    }

   private:
    std::size_t count_ = 0;
    std::size_t above_ = 0;
    double squares_ = 0.0;
    double largest_ = 0.0;
    Option option_{};
};

[[nodiscard]] const char* name_of(const OptionType type) {
    return type == OptionType::call ? "call" : "put";
}

// --- Lines ---------------------------------------------------------------------------------------

enum class Input { spot, volatility, rate, date };
constexpr std::array<const char*, 4> input_names{"spot", "volatility", "rate", "date"};

// The same option with another input: the log of its spot, its volatility, its rate, or the years
// that have passed since today.
[[nodiscard]] Option with(Option option, const Input input, const double place) {
    DividendProblem& problem = option.problem;
    switch (input) {
        case Input::spot:
            option.spot = dp::fast::exponential(place);
            break;
        case Input::volatility:
            problem.volatility = place;
            break;
        case Input::rate:
            problem.rate = place;
            break;
        case Input::date:
            problem.maturity -= place;
            for (dp::CashDividend& dividend : problem.dividends) {
                dividend.ex_time -= place;
            }
            break;
    }
    return option;
}

class Checker {
   public:
    Checker(const dp::fast::DividendModel& model, const DividendRequest& request,
            const Settings& settings)
        : pricer_(model), network_(model), request_(request), settings_(settings) {}

    [[nodiscard]] double price(const Option& option) const {
        return pricer_
            .quote<false>(option.type, option.terms(), option.spot, 1.0, option.problem.volatility)
            .quote;
    }
    [[nodiscard]] double share(const Option& option) const {
        return pricer_.share<false>(option.type, option.terms(), option.spot, 1.0,
                                    option.problem.volatility);
    }

    // Vega without the PDE, which would need more prices for it. It only says where a price has to
    // rise.
    [[nodiscard]] double fast_vega(const Option& option) const {
        const ExpiryTerms terms = option.terms();
        const double volatility = option.problem.volatility;
        return option.type == OptionType::call
                   ? dp::fast::stepped_call<true>(terms, option.spot, 1.0, volatility).vega
                   : network_.quote<true>(terms, option.spot, 1.0, volatility).vega;
    }

    // --- Rules along lines through the promised range ---

    enum Rule { bound, floor, wrong_way, chord, no_rise, rules };
    static constexpr std::array<const char*, rules> rule_names{
        "above its upper bound", "below its floor", "moves the wrong way", "above a straight line",
        "does not rise with the volatility"};
    using Broken = std::array<Amounts, rules>;

    [[nodiscard]] Broken check_line(const Option& option, const Input input) const {
        std::vector<double> places = input == Input::spot ? spots(option) : volatilities(option);
        std::erase_if(places,
                      [&](const double place) { return share(with(option, input, place)) < 1.0; });
        return check_places(option, input, places);
    }
    // The same for the prices at some places on a line, in ascending order.
    [[nodiscard]] Broken check_places(const Option& option, const Input input,
                                      const std::vector<double>& places) const {
        Broken broken;
        std::vector<double> prices;
        std::vector<double> stocks;
        std::vector<double> vegas;
        for (const double place : places) {
            const Option here = with(option, input, place);
            prices.push_back(price(here));
            stocks.push_back(here.spot);
            if (input == Input::volatility) {
                vegas.push_back(fast_vega(here));
            }
        }
        const bool falling = input == Input::spot && option.type == OptionType::put;
        std::vector<double> rising = prices;
        for (double& value : rising) {
            value = falling ? -value : value;
        }
        const std::vector<double> wrong = falls(rising);
        const std::vector<double> above =
            input == Input::spot ? above_chords(stocks, prices) : std::vector<double>{};
        for (std::size_t point = 0; point < places.size(); ++point) {
            const Option here = with(option, input, places[point]);
            const auto add = [&](const Rule rule, const double amount, const double limit) {
                broken[rule].add(amount / here.spot, limit, here);
            };
            const double most = here.type == OptionType::call ? here.spot : 1.0;
            add(bound, prices[point] - most, settings_.limit);
            add(floor, lowest_price(here) - prices[point], settings_.limit);
            add(wrong_way, wrong[point], settings_.limit);
            if (input == Input::spot) {
                add(chord, above[point], settings_.limit);
            } else if (point > 0U && std::min(vegas[point - 1U], vegas[point]) >
                                         settings_.visible_vega * here.spot) {
                // It has to rise, so the smallest number below zero is not enough.
                add(no_rise, prices[point - 1U] - prices[point],
                    -std::numeric_limits<double>::min());
            }
        }
        return broken;
    }

    // --- Where the pricer changes its way of computing ---

    // A number for each choice that it makes. The price can only jump where one of them changes.
    static constexpr std::size_t choices = 6;
    using Ways = std::array<std::uint64_t, choices>;
    [[nodiscard]] static const char* way_name(const OptionType type, const std::size_t way) {
        static constexpr std::array<const char*, choices> puts{
            "exercised today",
            "periods with exercise",
            "periods that begin with certain exercise",
            "number of points",
            "dividends that may take the whole stock",
            "periods after the first ex-date with exercise"};
        static constexpr std::array<const char*, choices> calls{
            "ex-dates with exercise", "number of points", "", "", "", ""};
        return (type == OptionType::call ? calls : puts)[way];
    }
    [[nodiscard]] Ways ways(const Option& option) const {
        const ExpiryTerms terms = option.terms();
        const double volatility = option.problem.volatility;
        if (option.type == OptionType::call) {
            const auto made = dp::fast::call_choices(terms, option.spot, 1.0, volatility);
            std::uint64_t points = 0;
            for (const std::uint16_t number : made.points) {
                points = 1'000'003U * points + number;
            }
            return {made.exercised, points, 0U, 0U, 0U, 0U};
        }
        const auto put = network_.put<false>(terms, option.spot, 1.0, volatility);
        const auto made = put.choices();
        std::uint64_t points = 256U * made.rich + made.today;
        if (terms.dividends.empty()) {
            const double distance = static_cast<double>(put.boundary_today()) /
                                    (volatility * std::sqrt(terms.maturity));
            points = std::abs(distance) < dp::fast::CloserPoints::reach ? 1U : 0U;
        }
        return {made.exercised ? 1U : 0U, made.used, made.certain, points,
                made.worthless,           made.later};
    }

    // What happens at one switch.
    struct Switch {
        std::size_t way;
        double jump;
        double wrong_way;
        Option option;
    };
    // At most one switch of each kind on a line through the promised range.
    [[nodiscard]] std::vector<Switch> switches(const Option& option, const Input input,
                                               RowRandom random) const {
        constexpr int intervals = 64;
        const Range range = search_range(option, input);
        std::vector<double> places;
        std::vector<Ways> found;
        for (int k = 0; k <= intervals; ++k) {
            const double place = range.low + (range.high - range.low) * k / intervals;
            const Option here = with(option, input, place);
            if (inside(here)) {
                places.push_back(place);
                found.push_back(ways(here));
            }
        }
        std::vector<Switch> result;
        for (std::size_t way = 0; way < choices; ++way) {
            std::vector<std::size_t> changes;
            for (std::size_t k = 1; k < places.size(); ++k) {
                if (found[k][way] != found[k - 1U][way]) {
                    changes.push_back(k);
                }
            }
            if (changes.empty()) {
                continue;
            }
            const std::size_t k = changes[static_cast<std::size_t>(
                random.between(0.0, static_cast<double>(changes.size())))];
            const auto [before, behind] = narrow(places[k - 1U], places[k], [&](const double at) {
                return ways(with(option, input, at))[way] == found[k - 1U][way];
            });
            const Option here = with(option, input, before);
            const double jump = price(with(option, input, behind)) - price(here);
            std::vector<double> line;
            const auto steps = static_cast<int>(settings_.steps);
            for (int j = -steps; j <= steps; ++j) {
                const double place = before + j * settings_.step;
                if (place >= range.low && place <= range.high) {
                    line.push_back(place);
                }
            }
            result.push_back(
                {way, std::abs(jump) / here.spot, wrong_way_on(option, input, line), here});
        }
        return result;
    }

    // --- The edges of the range ---

    struct Edge {
        std::string name;
        double difference;  // of both pricers at the edge of the promised range
        double jump;
        Broken broken;  // on a line from one range to beyond the other
        Option option;
    };
    // The edge that lies in one direction of an option in the promised range, if it is `wanted`.
    [[nodiscard]] std::optional<Edge> edge(
        const Option& option, const Input input, const double farthest,
        const std::function<bool(const std::string&)>& wanted) const {
        const double start =
            input == Input::spot ? std::log(option.spot) : option.problem.volatility;
        const auto share_at = [&](const double place) { return share(with(option, input, place)); };
        if (share_at(start) < 1.0 || share_at(farthest) == 1.0) {
            return std::nullopt;
        }
        const auto promised =
            narrow(start, farthest, [&](const double at) { return share_at(at) == 1.0; });
        const Option here = with(option, input, promised.first);
        std::string name = edge_name(here);
        if (!wanted(name)) {
            return std::nullopt;  // because the rest needs many prices of the PDE
        }
        const auto trained =
            narrow(start, farthest, [&](const double at) { return share_at(at) > 0.0; });
        const double direction = farthest > start ? 1.0 : -1.0;
        const double fine = direction * settings_.step;
        std::vector<double> line;
        for (int j = -static_cast<int>(settings_.steps); j <= static_cast<int>(settings_.steps);
             ++j) {
            line.push_back(promised.first + j * fine);
            line.push_back(trained.first + j * fine);
        }
        const double coarse = direction * settings_.volatility_step;
        for (double place = promised.first; direction * (trained.first - place) > 0.0;
             place += coarse) {
            line.push_back(place);
        }
        std::erase_if(line, [&](const double place) {
            return direction * (place - start) < 0.0 || direction * (farthest - place) < 0.0;
        });
        std::ranges::sort(line);
        // The fine and the coarse steps meet.
        const auto same = [&](const double one, const double other) {
            return other - one < 1e-6 * settings_.step;
        };
        line.erase(std::unique(line.begin(), line.end(), same), line.end());
        const Option there = with(option, input, trained.first);
        const auto jump = [&](const std::pair<double, double>& at) {
            return std::abs(price(with(option, input, at.second)) -
                            price(with(option, input, at.first)));
        };
        return Edge{std::move(name), difference(here),
                    larger(jump(promised) / here.spot, jump(trained) / there.spot),
                    check_places(option, input, line), here};
    }

    // --- Switches that neither the spot nor the volatility can cross ---

    // Where the pricer passes from the network to the PDE at once. All of them are about puts.
    enum Border { last_day, large_dividends, most_dividends, borders };
    static constexpr std::array<const char*, borders> border_names{
        "the last day before expiry", "every dividend above the interest", "one more dividend"};

    // The last put with the network's price on the way to that switch, made from a random one.
    [[nodiscard]] std::optional<Option> at_border(Option option, const Border border,
                                                  RowRandom random) const {
        const DividendRange& range = request_.range;
        DividendProblem& problem = option.problem;
        if (border == last_day) {
            const double passed = problem.maturity - range.maturity.low;
            std::erase_if(problem.dividends, [&](const dp::CashDividend& dividend) {
                return dividend.ex_time <= passed;
            });
            for (dp::CashDividend& dividend : problem.dividends) {
                dividend.ex_time -= passed;
            }
            problem.maturity = range.maturity.low;
            const Range spots = allowed_spots(range, problem);
            option.spot = dp::fast::exponential(random.between(spots.low, spots.high));
        } else if (border == large_dividends) {
            // Smaller dividends, so that one of them is worth as much as the interest.
            double least = std::numeric_limits<double>::infinity();
            double before = 0.0;
            for (const auto [date, amount] : problem.dividends) {
                least = std::min(least, amount / interest_of(problem, date - before));
                before = date;
            }
            if (problem.dividends.empty() || !(least > range.large)) {
                return std::nullopt;
            }
            for (dp::CashDividend& dividend : problem.dividends) {
                dividend.amount *= (1.0 + 1e-9) * range.large / least;
            }
        } else if (problem.dividends.size() != range.dividends) {
            return std::nullopt;
        }
        return inside(option) ? std::optional(option) : std::nullopt;
    }
    // How far the finished pricer lies above the PDE, relative to the spot.
    [[nodiscard]] double difference(const Option& option) const {
        const double other = dp::fast::pde_quote<false>(option.type, option.terms(), option.spot,
                                                        1.0, option.problem.volatility);
        return (price(option) - other) / option.spot;
    }

    [[nodiscard]] Range search_range(const Option& option, const Input input) const {
        const DividendProblem& problem = option.problem;
        switch (input) {
            case Input::spot:
                return allowed_spots(request_.range, problem);
            case Input::volatility:
                return {request_.range.volatility.low, highest_volatility(option)};
            case Input::rate:
                return {std::max(request_.range.rate.low, 0.8 * problem.rate),
                        std::min(request_.range.rate.high, 1.2 * problem.rate)};
            default:
                return {0.0, 0.9 * first_date(problem)};
        }
    }

   private:
    [[nodiscard]] double highest_volatility(const Option& option) const {
        const DividendRange& range = request_.range;
        const double root = std::sqrt(option.problem.maturity);
        double paid = 0.0;
        for (const dp::CashDividend& dividend : option.problem.dividends) {
            paid += dividend.amount;
        }
        double highest = std::min(range.volatility.high, range.deviation / root);
        if (paid > 0.0) {
            highest = std::min(highest, std::log(option.spot / paid) / (range.zero_spot * root));
        }
        return highest;
    }
    // Whether the option lies in the promised range, so that no PDE is a part of its price.
    [[nodiscard]] bool inside(const Option& option) const {
        const double first = first_date(option.problem);
        return first > 0.0 && allowed(request_.range, option.problem) && share(option) == 1.0;
    }

    [[nodiscard]] std::vector<double> spots(const Option& option) const {
        const Range range = search_range(option, Input::spot);
        const auto spread = [](std::vector<double>& places, const double low, const double high,
                               const std::size_t points) {
            for (std::size_t k = 0; k < points; ++k) {
                places.push_back(low + (high - low) * static_cast<double>(k) /
                                           static_cast<double>(points - 1U));
            }
        };
        std::vector<double> places;
        spread(places, range.low, range.high, settings_.spot_points);
        double middle = 0.0;  // the strike
        if (option.type == OptionType::put) {
            const auto put =
                network_.put<false>(option.terms(), option.spot, 1.0, option.problem.volatility);
            if (put.exercise_pays()) {
                middle = std::log(option.spot) + static_cast<double>(put.boundary_today());
            }
        }
        const double reach =
            settings_.near * option.problem.volatility * std::sqrt(option.problem.maturity);
        const double low = std::max(range.low, middle - reach);
        const double high = std::min(range.high, middle + reach);
        if (low < high) {
            spread(places, low, high, settings_.points_near);
        }
        std::ranges::sort(places);
        return places;
    }
    [[nodiscard]] std::vector<double> volatilities(const Option& option) const {
        const Range range = search_range(option, Input::volatility);
        std::vector<double> places;
        // The last step may be shorter than the others, but not nearly zero.
        for (double place = range.low; place < range.high - 0.01 * settings_.volatility_step;
             place += settings_.volatility_step) {
            places.push_back(place);
        }
        places.push_back(range.high);
        return places;
    }

    // What an option is worth at least: exercise today, or a European price. For a call, that is
    // the value of a contract to buy the stock at expiry.
    [[nodiscard]] double lowest_price(const Option& option) const {
        const DividendProblem& problem = option.problem;
        if (option.type == OptionType::put) {
            const auto european =
                network_.put<false>(option.terms(), option.spot, 1.0, problem.volatility)
                    .european();
            return std::max(1.0 - option.spot, option.spot * european.value);
        }
        double forward = option.spot * std::exp(-problem.yield * problem.maturity);
        for (const auto [date, amount] : problem.dividends) {
            forward -=
                amount * std::exp(-problem.rate * date - problem.yield * (problem.maturity - date));
        }
        return std::max(option.spot - 1.0, forward - std::exp(-problem.rate * problem.maturity));
    }

    // Halves the distance between two places until there is nothing in between. `same` says whether
    // a place belongs to the first one.
    template <class Same>
    [[nodiscard]] static std::pair<double, double> narrow(double before, double behind,
                                                          const Same& same) {
        for (int k = 0; k < 60; ++k) {
            const double middle = 0.5 * (before + behind);
            if (middle == before || middle == behind) {
                break;
            }
            (same(middle) ? before : behind) = middle;
        }
        return {before, behind};
    }

    // The largest move in the wrong direction on a line, relative to the spot.
    [[nodiscard]] double wrong_way_on(const Option& option, const Input input,
                                      const std::vector<double>& places) const {
        if (input != Input::spot && input != Input::volatility) {
            return 0.0;
        }
        const bool falling = input == Input::spot && option.type == OptionType::put;
        std::vector<double> values;
        for (const double place : places) {
            const double here = price(with(option, input, place));
            values.push_back(falling ? -here : here);
        }
        const std::vector<double> wrong = falls(values);
        double largest = 0.0;
        for (std::size_t point = 0; point < places.size(); ++point) {
            largest = larger(largest, wrong[point] / with(option, input, places[point]).spot);
        }
        return largest;
    }

    // The limit that an option at an edge of the promised range has reached.
    [[nodiscard]] std::string edge_name(const Option& option) const {
        if (option.type == OptionType::call) {
            return "exercise because of the borrow cost";
        }
        const DividendRange& range = request_.range;
        const double volatility = option.problem.volatility;
        const double deviation = volatility * std::sqrt(option.problem.maturity);
        double paid = 0.0;
        for (const dp::CashDividend& dividend : option.problem.dividends) {
            paid += dividend.amount;
        }
        const std::array<std::pair<const char*, double>, 5> all{
            std::pair{"lowest volatility", volatility / range.volatility.low},
            {"highest volatility", volatility / range.volatility.high},
            {"highest volatility for the time to expiry", deviation / range.deviation},
            {"all dividends relative to the spot", paid / option.spot / range.all_dividends},
            {"all dividends relative to the spot and the volatility",
             paid > 0.0 ? -std::log(paid / option.spot) / (range.zero_spot * deviation) : 0.0}};
        return std::ranges::min_element(
                   all, {}, [](const auto& each) { return std::abs(each.second - 1.0); })
            ->first;
    }

    DividendOptionPricer pricer_;
    dp::fast::DividendPricer network_;
    const DividendRequest& request_;
    const Settings& settings_;
};

// --- The tests -----------------------------------------------------------------------------------

constexpr std::array both_types{OptionType::put, OptionType::call};

[[nodiscard]] Option random_option(const DividendRequest& request, const std::uint64_t partition,
                                   const std::uint64_t row, const OptionType type) {
    DividendSample drawn =
        sample(request.strata, request.range, 1U, RowRandom(request.seed, partition, row));
    return {type, std::move(drawn.problem), drawn.spots[0]};
}

void test_lines(const Checker& checker, const DividendRequest& request) {
    using Broken = Checker::Broken;
    constexpr std::array inputs{Input::spot, Input::volatility};
    std::vector<std::array<std::array<Broken, 2>, 2>> rows(request.rows);
    on_all_cores(request.rows, [&](const std::size_t row) {
        for (std::size_t t = 0; t < 2U; ++t) {
            const Option option = random_option(request, 0U, row, both_types[t]);
            for (std::size_t i = 0; i < 2U; ++i) {
                rows[row][t][i] = checker.check_line(option, inputs[i]);
            }
        }
    });
    for (std::size_t t = 0; t < 2U; ++t) {
        for (std::size_t i = 0; i < 2U; ++i) {
            for (std::size_t rule = 0; rule < Checker::rules; ++rule) {
                Amounts all;
                std::size_t lines = 0;  // with at least one amount
                for (const auto& row : rows) {
                    all.add(row[t][i][rule]);
                    lines += row[t][i][rule].count() > 0U ? 1U : 0U;
                }
                if (all.count() > 0U) {
                    std::cout << "{\"test\": \"lines\", \"type\": \"" << name_of(both_types[t])
                              << "\", \"input\": \"" << input_names[static_cast<int>(inputs[i])]
                              << "\", \"rule\": \"" << Checker::rule_names[rule]
                              << "\", \"lines\": " << lines << ", \"amounts\": " << all.json()
                              << "}\n";
                }
            }
        }
    }
}

void test_switches(const Checker& checker, const DividendRequest& request,
                   const Settings& settings) {
    constexpr std::size_t block = 2000;
    for (const OptionType type : both_types) {
        for (const Input input : {Input::spot, Input::volatility, Input::rate, Input::date}) {
            std::array<Amounts, Checker::choices> jumps;
            std::array<Amounts, Checker::choices> wrong_ways;
            std::size_t first = 0;
            const auto enough = [&] {
                for (std::size_t way = 0; way < Checker::choices; ++way) {
                    const bool exists = *Checker::way_name(type, way) != '\0';
                    if (exists && jumps[way].count() < settings.switches) {
                        return false;
                    }
                }
                return true;
            };
            for (; first < settings.most_rows && !enough(); first += block) {
                std::vector<std::vector<Checker::Switch>> found(block);
                on_all_cores(block, [&](const std::size_t row) {
                    const std::uint64_t number = first + row;
                    found[row] = checker.switches(random_option(request, 1U, number, type), input,
                                                  RowRandom(request.seed, 2U, number));
                });
                for (const auto& row : found) {
                    for (const auto& each : row) {
                        if (jumps[each.way].count() < settings.switches) {
                            jumps[each.way].add(each.jump, settings.limit, each.option);
                            wrong_ways[each.way].add(each.wrong_way, settings.limit, each.option);
                        }
                    }
                }
            }
            for (std::size_t way = 0; way < Checker::choices; ++way) {
                const std::string name = Checker::way_name(type, way);
                if (!name.empty()) {
                    std::cout << "{\"test\": \"switches\", \"type\": \"" << name_of(type)
                              << "\", \"input\": \"" << input_names[static_cast<int>(input)]
                              << "\", \"switch\": \"" << name << "\", \"rows\": " << first
                              << ", \"jump\": " << jumps[way].json()
                              << ", \"wrong_way\": " << wrong_ways[way].json() << "}\n";
                }
            }
        }
    }
}

void test_edges(const Checker& checker, const DividendRequest& request, const Settings& settings) {
    struct Results {
        std::string name;
        std::size_t rows;  // random options until there are enough
        Amounts both_ways;
        std::vector<double> differences;
        Amounts jumps;
        Checker::Broken broken;
    };
    constexpr std::size_t block = 256;
    for (const OptionType type : both_types) {
        for (const auto& [input, up] : {std::pair{Input::spot, false},
                                        {Input::spot, true},
                                        {Input::volatility, false},
                                        {Input::volatility, true}}) {
            // A put has no edge at high spots, and a call only has one if it is worth a lot.
            if (type == OptionType::put ? input == Input::spot && up : !up) {
                continue;
            }
            std::vector<Results> results;
            const auto wanted = [&](const std::string& name) {
                const auto place = std::ranges::find(results, name, &Results::name);
                return place == results.end() || place->jumps.count() < settings.edges;
            };
            for (std::size_t first = 0; first < settings.most_rows; first += block) {
                std::vector<std::optional<Checker::Edge>> found(block);
                on_all_cores(block, [&](const std::size_t row) {
                    const Option option = random_option(request, 3U, first + row, type);
                    const double farthest = input == Input::volatility ? (up ? 1.3 : 0.035)
                                            : up ? std::log(request.range.spot.high)
                                                 : std::log(request.range.spot.low);
                    found[row] = checker.edge(option, input, farthest, wanted);
                });
                for (const auto& each : found) {
                    if (!each) {
                        continue;
                    }
                    auto place = std::ranges::find(results, each->name, &Results::name);
                    if (place == results.end()) {
                        results.push_back({each->name, 0, {}, {}, {}, {}});
                        place = results.end() - 1;
                    }
                    if (place->jumps.count() < settings.edges) {
                        place->rows = first + block;
                        place->both_ways.add(std::abs(each->difference), settings.limit,
                                             each->option);
                        place->differences.push_back(each->difference);
                        place->jumps.add(each->jump, settings.limit, each->option);
                        for (std::size_t rule = 0; rule < Checker::rules; ++rule) {
                            place->broken[rule].add(each->broken[rule]);
                        }
                    }
                }
                if (!results.empty() && std::ranges::all_of(results, [&](const Results& each) {
                        return each.jumps.count() >= settings.edges;
                    })) {
                    break;
                }
            }
            for (const Results& each : results) {
                std::cout << "{\"test\": \"edges\", \"type\": \"" << name_of(type)
                          << "\", \"input\": \"" << input_names[static_cast<int>(input)]
                          << "\", \"switch\": \"" << each.name << "\", \"rows\": " << each.rows
                          << ", \"both_ways\": " << each.both_ways.json()
                          << ", \"differences\": " << numbers(each.differences)
                          << ", \"jump\": " << each.jumps.json() << ", \"line\": {";
                for (std::size_t rule = 0; rule < Checker::rules; ++rule) {
                    std::cout << (rule > 0U ? ", \"" : "\"") << Checker::rule_names[rule]
                              << "\": " << each.broken[rule].json();
                }
                std::cout << "}}\n";
            }
        }
    }
}

void test_borders(const Checker& checker, const DividendRequest& request,
                  const Settings& settings) {
    constexpr std::size_t block = 2000;
    for (int k = 0; k < Checker::borders; ++k) {
        const auto border = static_cast<Checker::Border>(k);
        Amounts all;
        std::size_t first = 0;
        for (; first < settings.most_rows && all.count() < settings.edges; first += block) {
            std::vector<std::optional<Option>> found(block);
            for (std::size_t row = 0; row < block; ++row) {
                found[row] =
                    checker.at_border(random_option(request, 4U, first + row, OptionType::put),
                                      border, RowRandom(request.seed, 5U, first + row));
            }
            std::erase(found, std::nullopt);
            found.resize(std::min(found.size(), settings.edges - all.count()));
            std::vector<double> amounts(found.size());
            on_all_cores(found.size(), [&](const std::size_t index) {
                amounts[index] = std::abs(checker.difference(*found[index]));
            });
            for (std::size_t index = 0; index < found.size(); ++index) {
                all.add(amounts[index], settings.limit, *found[index]);
            }
        }
        std::cout << "{\"test\": \"borders\", \"type\": \"put\", \"switch\": \""
                  << Checker::border_names[border] << "\", \"rows\": " << first
                  << ", \"both_ways\": " << all.json() << "}\n";
    }
}

void run(const std::string& folder, const std::string& part) {
    Settings settings{};
    const DividendRequest request = read_request(
        std::cin,
        {"spot_points", "points_near", "near", "volatility_step", "visible_vega", "switches",
         "most_rows", "edges", "steps", "step", "limit"},
        [&](const std::string& name, std::istream& stream) {
            const auto read = [&](const char* const known, auto& value) {
                if (name != known) {
                    return false;
                }
                stream >> value;
                return true;
            };
            return read("spot_points", settings.spot_points) ||
                   read("points_near", settings.points_near) || read("near", settings.near) ||
                   read("volatility_step", settings.volatility_step) ||
                   read("visible_vega", settings.visible_vega) ||
                   read("switches", settings.switches) || read("most_rows", settings.most_rows) ||
                   read("edges", settings.edges) || read("steps", settings.steps) ||
                   read("step", settings.step) || read("limit", settings.limit);
        });
    const Checker checker(dp::fast::read_dividend_model(folder), request, settings);
    const auto wanted = [&](const char* const name) { return part.empty() || part == name; };
    if (wanted("lines")) {
        test_lines(checker, request);
    }
    if (wanted("switches")) {
        test_switches(checker, request, settings);
    }
    if (wanted("edges")) {
        test_edges(checker, request, settings);
    }
    if (wanted("borders")) {
        test_borders(checker, request, settings);
    }
}

}  // namespace

int main(const int count, const char* const* const arguments) {
    const std::array<std::string, 4> parts{"lines", "switches", "edges", "borders"};
    const std::string part = count == 3 ? arguments[2] : "";
    if (count != 2 && (count != 3 || std::ranges::find(parts, part) == parts.end())) {
        std::cerr << "usage: dp_check_dividend_shape MODEL [lines|switches|edges|borders] "
                     "< settings > results\n";
        return 2;
    }
    try {
        run(arguments[1], part);
    } catch (const std::exception& error) {
        std::cerr << "dp_check_dividend_shape: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
