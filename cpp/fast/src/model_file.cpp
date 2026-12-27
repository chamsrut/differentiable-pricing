#include "model_file.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "sha256.hpp"

static_assert(std::endian::native == std::endian::little, "model files are little-endian");

namespace dp::fast {
namespace {

// What this code can do. A manifest that says anything else is refused.
constexpr std::string_view format = "american-network/1";
constexpr std::string_view activation = "x/sqrt(1+x^2)";
constexpr std::string_view number_format = "float32";
struct FormDescription {
    Form form;
    std::string_view name;
    std::string_view inputs;
    std::size_t hidden_layers;
    std::size_t outputs;
};
constexpr std::string_view boundary_inputs =
    "ln(0.01+a+m) asinh((b-a)/((a+m+0.001)*v)) ln(0.01+a) ln(0.02+v)";
constexpr std::array<FormDescription, 4> forms{{
    {Form::corrects_first_guess, "corrects_first_guess", boundary_inputs, 2, 7},
    {Form::whole_boundary, "whole_boundary", boundary_inputs, 2, 7},
    {Form::corrects_shared_curve, "corrects_shared_curve", boundary_inputs, 2, 7},
    {Form::premium, "premium", "ln(S/K)/v ln(0.01+a) asinh(10*(a-b)) ln(0.02+v)", 3, 1},
}};

// For the reader only.
constexpr std::array<std::string_view, 7> notes{"name",   "dataset", "attempt", "selected_step",
                                                "source", "commit",  "limits"};

[[nodiscard]] std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// All numbers in a text, which must hold nothing else.
[[nodiscard]] std::vector<double> numbers(const std::string& text) {
    std::istringstream stream(text);
    std::vector<double> values;
    bool good = true;
    for (std::string word; stream >> word;) {
        double value{};
        const char* const end = word.data() + word.size();
        const auto [stop, error] = std::from_chars(word.data(), end, value);
        good = good && error == std::errc{} && stop == end && std::isfinite(value);
        values.push_back(value);
    }
    if (!good || values.empty()) {
        throw std::runtime_error("the model needs numbers, not: " + text);
    }
    return values;
}

class Manifest {
   public:
    explicit Manifest(const std::string& text) {
        // The last line is the digest of everything before it.
        constexpr std::string_view label = "sha256 ";
        const std::size_t last = text.size() < 2U ? 0U : text.rfind('\n', text.size() - 2U) + 1U;
        if (text.substr(last) != std::string(label) + sha256(text.substr(0, last)) + '\n') {
            throw std::runtime_error("the manifest was changed or is incomplete");
        }
        std::istringstream lines(text.substr(0, last));
        for (std::string line; std::getline(lines, line);) {
            const std::size_t space = line.find(' ');
            const std::string name = line.substr(0, space);
            const std::string value = space == std::string::npos ? "" : line.substr(space + 1U);
            if (name == "stratum") {
                strata_.push_back(value);
            } else if (!values_.emplace(name, value).second) {
                throw std::runtime_error("the manifest gives " + name + " twice");
            }
        }
    }

    // Returns a value and forgets it, so that what is left at the end is unknown.
    [[nodiscard]] std::string take(const std::string& name) {
        const auto found = values_.find(name);
        if (found == values_.end()) {
            throw std::runtime_error("the manifest does not give " + name);
        }
        std::string value = std::move(found->second);
        values_.erase(found);
        return value;
    }
    void require(const std::string& name, const std::string_view expected) {
        if (take(name) != expected) {
            throw std::runtime_error("this program cannot use the model's " + name);
        }
    }
    void expect_end() const {
        if (!values_.empty()) {
            throw std::runtime_error("unknown setting in the manifest: " + values_.begin()->first);
        }
    }
    [[nodiscard]] const std::vector<std::string>& strata() const { return strata_; }

   private:
    std::map<std::string, std::string> values_;
    std::vector<std::string> strata_;
};

// One line of the manifest: put, call, or both, and then the ends of five intervals.
void add_stratum(std::vector<TrainedBox>& boxes, const std::string& line) {
    const std::string type = line.substr(0, line.find(' '));
    const std::vector<double> ends = numbers(line.substr(type.size()));
    if ((type != "put" && type != "call" && type != "both") || ends.size() != 10U) {
        throw std::runtime_error("cannot read a stratum of the manifest: " + line);
    }
    const auto interval = [&](const std::size_t index) {
        const Interval result{ends[2U * index], ends[2U * index + 1U]};
        const bool must_be_positive = index == 1U || index == 4U;  // the maturity, the volatility
        if (result.low > result.high || (must_be_positive && result.low <= 0.0)) {
            throw std::runtime_error("a stratum has an impossible interval: " + line);
        }
        return result;
    };
    for (const auto& [name, option] :
         {std::pair{"put", dp::OptionType::put}, {"call", dp::OptionType::call}}) {
        if (type == name || type == "both") {
            boxes.push_back(
                {option, interval(0), interval(1), interval(2), interval(3), interval(4)});
        }
    }
}

void read_test_vectors(Model& model, const std::string& text) {
    std::istringstream lines(text);
    std::string line;
    std::getline(lines, line);  // the names of the columns
    while (std::getline(lines, line)) {
        const std::string type = line.substr(0, line.find(','));
        std::replace(line.begin(), line.end(), ',', ' ');
        const std::vector<double> row = numbers(line.substr(type.size()));
        if ((type != "put" && type != "call") || row.size() != 9U) {
            throw std::runtime_error("cannot read a test vector");
        }
        model.test_contracts.push_back({type == "put" ? dp::OptionType::put : dp::OptionType::call,
                                        {row[0], row[1], row[2], row[3], row[4], row[5]}});
        model.test_results.push_back({row[6], row[7], row[8]});
    }
}

}  // namespace

Model read_model(const std::filesystem::path& folder) {
    Manifest manifest(read_file(folder / "manifest.txt"));
    const auto checked_file = [&](const std::string& name) {
        std::string bytes = read_file(folder / name);
        const std::string setting = name.substr(0, name.find('.')) + "_sha256";
        if (sha256(bytes) != manifest.take(setting)) {
            throw std::runtime_error(name + " is not the file that the manifest describes");
        }
        return bytes;
    };

    Model model{};
    manifest.require("format", format);
    const std::string form = manifest.take("form");
    const auto description = std::find_if(forms.begin(), forms.end(),
                                          [&](const auto& each) { return each.name == form; });
    if (description == forms.end()) {
        throw std::runtime_error("this program does not know the form " + form);
    }
    model.form = description->form;
    manifest.require("inputs", description->inputs);
    manifest.require("activation", activation);
    manifest.require("number_format", number_format);

    const std::vector<double> low = numbers(manifest.take("input_low"));
    const std::vector<double> high = numbers(manifest.take("input_high"));
    if (low.size() != model.inputs.size() || high.size() != model.inputs.size()) {
        throw std::runtime_error("the manifest needs a range for every input");
    }
    for (std::size_t input = 0; input < model.inputs.size(); ++input) {
        model.inputs[input] = {low[input], high[input]};
        if (!(low[input] < high[input])) {
            throw std::runtime_error("the manifest gives an empty range for an input");
        }
    }

    std::size_t count = 0;
    for (const double width : numbers(manifest.take("widths"))) {
        if (!(width >= 1.0 && width <= 1024.0 && width == std::floor(width))) {
            throw std::runtime_error("the manifest gives an impossible number of neurons");
        }
        model.widths.push_back(static_cast<std::size_t>(width));
        if (model.widths.size() > 1U) {
            count += (model.widths[model.widths.size() - 2U] + 1U) * model.widths.back();
        }
    }
    if (model.widths.size() != description->hidden_layers + 2U ||
        model.widths.front() != model.inputs.size() ||
        model.widths.back() != description->outputs) {
        throw std::runtime_error("this program cannot use the model's layers");
    }

    const std::string bytes = checked_file("weights.bin");
    if (bytes.size() != count * sizeof(float)) {
        throw std::runtime_error("the number of weights does not fit the layers");
    }
    std::vector<float> weights(count);
    std::memcpy(weights.data(), bytes.data(), bytes.size());
    model.weights.assign(weights.begin(), weights.end());
    if (!std::all_of(weights.begin(), weights.end(),
                     [](const float x) { return std::isfinite(x); })) {
        throw std::runtime_error("a weight is not a finite number");
    }

    const std::vector<double> deviation = numbers(manifest.take("largest_deviation"));
    if (deviation.size() != 1U || deviation.front() <= 0.0) {
        throw std::runtime_error("the largest deviation must be one positive number");
    }
    model.largest_deviation = deviation.front();
    for (const std::string& stratum : manifest.strata()) {
        add_stratum(model.trained, stratum);
    }
    read_test_vectors(model, checked_file("test_vectors.csv"));
    if (model.trained.empty() || model.test_contracts.empty()) {
        throw std::runtime_error("the model needs a trained range and test vectors");
    }
    for (const std::string_view note : notes) {
        static_cast<void>(manifest.take(std::string(note)));
    }
    manifest.expect_end();
    return model;
}

}  // namespace dp::fast
