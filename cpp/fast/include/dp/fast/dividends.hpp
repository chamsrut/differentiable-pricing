#pragma once

// What the pricers for American options on stocks with cash dividends share (task 10C).
namespace dp::fast {

// Vega is per unit of volatility, theta per year, and rho per unit of rate. Theta is for a date
// that moves on towards fixed ex-dates and a fixed expiry.
struct AllGreeks {
    double price;
    double delta;
    double gamma;
    double vega;
    double theta;
    double rho;
};

}  // namespace dp::fast
