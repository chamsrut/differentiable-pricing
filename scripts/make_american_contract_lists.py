"""Write the contract lists that test and time the fast American pricers (task 10A).

Run once by hand, about half a minute on four cores:

    python3 -m pip install QuantLib==1.44.1
    python3 scripts/make_american_contract_lists.py

QuantLib is not a dependency of this project. Its prices are committed next to the contracts, and
the C++ tests compare against them. The lists belong to no dataset partition.
"""

import csv
import math
import random
import tomllib
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import QuantLib as ql

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/american_dataset_v2.toml"
OUTPUT = ROOT / "cpp/fast/data"
HEADER = ("type", "spot", "strike", "maturity", "rate", "dividend_yield", "volatility")
Contract = tuple[str, float, float, float, float, float, float]

# QuantLib prices options that expire on a date. The price depends on the maturity only through
# rate * T, yield * T, and volatility^2 * T, so every contract is restated with this maturity.
DAYS = 1000
YEARS = DAYS / 365.0
TODAY = ql.Date(15, 1, 2026)


def quantlib_price(contract: Contract, quick: bool = False) -> float:
    """QuantLib's ALO engine, converged to about 1e-10 of spot, or 1e-7 when quick."""
    kind, spot, strike, maturity, rate, dividend_yield, volatility = contract
    ql.Settings.instance().evaluationDate = TODAY
    scale = maturity / YEARS
    day_count = ql.Actual365Fixed()

    def curve(value: float) -> ql.YieldTermStructureHandle:
        return ql.YieldTermStructureHandle(ql.FlatForward(TODAY, value * scale, day_count))

    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        curve(dividend_yield),
        curve(rate),
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(TODAY, ql.NullCalendar(), volatility * math.sqrt(scale), day_count)
        ),
    )
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql.Option.Put if kind == "put" else ql.Option.Call, strike),
        ql.AmericanExercise(TODAY, TODAY + DAYS),
    )
    if quick:
        scheme = ql.QdFpAmericanEngine.accurateScheme()
    else:
        scheme = ql.QdFpTanhSinhIterationScheme(32, 32, 1e-12)
    option.setPricingEngine(ql.QdFpAmericanEngine(process, scheme))
    return option.NPV()


def sample(rng: random.Random, strata: list[dict], largest_deviation: float) -> Contract:
    stratum = rng.choices(strata, [entry["weight"] for entry in strata])[0]
    kind = rng.choice(("put", "call")) if stratum["type"] == "both" else stratum["type"]
    spot, maturity, rate, dividend_yield, volatility = (
        rng.uniform(*stratum[name])
        for name in ("spot", "maturity", "rate", "dividend_yield", "volatility")
    )
    widest = largest_deviation * volatility * math.sqrt(maturity)
    low, high = stratum["log_moneyness"]
    log_moneyness = rng.uniform(max(low, -widest), min(high, widest))
    strike = spot * math.exp(-log_moneyness)
    return tidy(kind, spot, strike, maturity, rate, dividend_yield, volatility)


def tidy(kind: str, spot: float, strike: float, *others: float) -> Contract:
    return (kind, round(spot, 2), round(strike, 2), *(round(value, 6) for value in others))


def near_boundary(rng: random.Random, contract: Contract) -> Contract | None:
    """Move the strike so that the spot is close to where the option is exercised."""
    kind, spot, _, maturity, rate, dividend_yield, volatility = contract
    if (rate if kind == "put" else dividend_yield) <= 0.0:
        return None  # never exercised early
    sign = -1.0 if kind == "put" else 1.0
    others = (maturity, rate, dividend_yield, volatility)

    # Bisect for the strike at which the option stops being worth more than its exercise value.
    held, exercised = 0.0, 1.0
    for _ in range(18):
        middle = 0.5 * (held + exercised)
        strike = spot * math.exp(-sign * middle)
        price = quantlib_price((kind, spot, strike, *others), quick=True)
        premium = price - sign * (spot - strike)
        held, exercised = (middle, exercised) if premium > 1e-6 * spot else (held, middle)

    # From just inside the exercise region to 0.4 standard deviations outside it.
    distance = rng.uniform(-0.1, 0.4) * volatility * math.sqrt(maturity)
    log_moneyness = exercised - distance
    if log_moneyness > 0.7:
        return None  # outside the sampled strikes, or no boundary was found
    return tidy(kind, spot, spot * math.exp(-sign * log_moneyness), *others)


def near_boundary_job(arguments: tuple[int, Contract]) -> Contract | None:
    seed, contract = arguments
    return near_boundary(random.Random(seed), contract)


def chain() -> Iterator[Contract]:
    """Puts and calls on 128 strikes that share one maturity and one volatility."""
    for kind in ("put", "call"):
        for index in range(128):
            yield (kind, 100.0, 68.5 + 0.5 * index, 0.25, 0.04, 0.012, 0.2)


def main() -> None:
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    largest = config["sampling"]["largest_deviation"]

    def draw(seed: int, strata: str, count: int) -> list[Contract]:
        rng = random.Random(seed)
        return [sample(rng, config[strata], largest) for _ in range(count)]

    with Pool() as pool:
        candidates = enumerate(draw(2, "strata", 600))
        boundary = [row for row in pool.imap(near_boundary_job, candidates, 4) if row]
        lists = {
            "random": draw(1, "strata", 1000),
            "near_boundary": boundary[:200],
            "chain": list(chain()),
            "stress": draw(3, "stress_strata", 200),
        }
        OUTPUT.mkdir(exist_ok=True)
        for name, contracts in lists.items():
            prices = pool.map(quantlib_price, contracts, 4)
            with (OUTPUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow((*HEADER, "quantlib_price"))
                writer.writerows(
                    (*row, f"{price:.12g}") for row, price in zip(contracts, prices, strict=True)
                )
            print(f"{name}: {len(contracts)} contracts", flush=True)


if __name__ == "__main__":
    main()
