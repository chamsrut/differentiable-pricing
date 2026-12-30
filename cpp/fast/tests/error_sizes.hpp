#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// The sizes of some errors, for limits on the typical and on the largest ones.
class Errors {
   public:
    // A result that is not a number must not disappear in the sorting below.
    void add(const double error) {
        sizes_.push_back(std::isfinite(error) ? std::abs(error) : 1e300);
    }

    [[nodiscard]] std::size_t count() const { return sizes_.size(); }
    [[nodiscard]] double rmse() const {
        double squares = 0.0;
        for (const double size : sizes_) {
            squares += size * size;
        }
        return std::sqrt(squares / static_cast<double>(count()));
    }
    // The size that this share of all errors does not exceed.
    [[nodiscard]] double most_of(const double share) const {
        std::vector<double> sorted = sizes_;
        std::sort(sorted.begin(), sorted.end());
        const auto place = static_cast<std::size_t>(share * static_cast<double>(count()));
        return sorted.at(std::min(place, count() - 1U));
    }
    [[nodiscard]] double largest() const { return most_of(1.0); }

   private:
    std::vector<double> sizes_;
};
