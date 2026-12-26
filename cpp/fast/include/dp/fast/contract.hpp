#pragma once

#include "dp/option.hpp"

namespace dp::fast {

struct Contract {
    dp::OptionType type;
    dp::VanillaOptionInput input;
};

struct Greeks {
    double price;
    double delta;
    double vega;  // per unit of volatility: 0.01 of volatility changes the price by vega / 100
};

}  // namespace dp::fast
