# Task 10C: Cash dividends

## Status

`Active`. The project owner approved the design and the [open values](#open-values) before any
network was trained (DEC-063). Gates 1 and 2 have passed. In the [first speed
comparison](#first-speed-comparison), the network's pricer was 2.7 times as fast as the best
classical method for single prices, and the limit is 3 times. **That limit was missed.** The project
owner decided to go on, and to let the speed for a [whole stock](#whole-stock) decide instead
(DEC-065). There, an untrained network keeps the limit: its pricer needs 58% to 76% of the time of
the fastest classical method, and the limit is 80%. The [first rental](#results-of-the-attempts) made
the dataset and trained attempts 1 to 4 (DEC-074). Gate 3 passed for all four. Gate 4 passed for the
first three, which keep [every error limit](#all-errors-on-validation) on `validation`, and failed
for the control (DEC-076). Their shape and their speed still have to be measured.

Some parts of the plan changed before the training: [the networks](#attempts), [their
training](#dataset-and-training), [one edge of the range](#open-values), and [which puts count for
gamma](#errors). The project owner approved these changes (DEC-071). Just before the rental, tests
found two flaws in the pricer and two in the code for the training. They are corrected (DEC-072,
DEC-073), and the project owner approved what that changes in the training (DEC-074). After some
results were known, two rules followed: what [gate 6](#shape-and-switches) asks for at the edges of
the range, and how the largest [errors of rho](#errors) count. The project owner approved both,
before any trained network was measured at these edges and before a holdout was opened (DEC-077).

This is step 3 of
[../../american-neural-architecture-freeze-v2.4.md](../../american-neural-architecture-freeze-v2.4.md)
(DEC-050).

## Objective

Answer one question about American options on stocks that pay cash dividends: **can a small network,
served in C++, price them faster than the best other method at the same error?** The other methods
include a table that was made for a single stock, and a classical method that shares its work
between the strikes of a stock.

- **Go:** a network passes every gate below, including the final set, which nobody has opened
  before.
- **No-go:** the speed limit for a whole stock is out of reach, the declared attempts run out, or
  the chosen network fails on the second holdout or on the final set. Steps 4 and 5 then use the
  classical method, which needs no training (DEC-065).

Both are valid results, and both are reported.

## Motivation

In step 2 a lookup table was as good as the network, because the job had only three inputs. With
cash dividends, the exercise boundary also depends on the size and the date of every dividend. A
table for all of that would be far too large. A table can still cover one stock, but it has to be
filled again whenever a rate, the borrow cost, or an expected dividend changes. A network is trained
once, for all stocks.

SPY and most US stocks pay cash dividends, so steps 4 and 5 need this pricer. This step also settles
the open condition of step 2 (DEC-062): the price must not fall where the pricer switches to another
method.

## Authoritative inputs

- [../../american-neural-architecture-freeze-v2.4.md](../../american-neural-architecture-freeze-v2.4.md),
  sections 3 to 13, 16, and 17. It wins over this file. This plan [changed its section
  13](#a-change-to-the-roadmap).
- [../../pde-numerical-contract.md](../../pde-numerical-contract.md) for the dividend model.
- [task-10b-network-inside-the-formula.md](task-10b-network-inside-the-formula.md), its frozen
  results, and DEC-060 to DEC-062 in [../../decision-log.md](../../decision-log.md).
- [../../../AGENTS.md](../../../AGENTS.md), "Long numerical runs".

## The design

Between two dividends the stock has a constant volatility $\sigma$, rate $r$, and yield $q$. The
yield stands for a borrow cost here, so it is never negative. On each ex-date the stock falls by the
cash dividend, and the holder may exercise just before.

**Puts** use the idea of step 2. The network gives the exercise boundary, the spot below which it is
best to exercise. A formula does the rest.

1. **Formula.** The price is the European price plus an integral with one part for each period
   between two dividends. This is known ([Göttsche and Vellekoop,
   2011](https://dare.uva.nl/id/eb00dcc1-e109-42bb-90d6-f762a70c3d83)). After a dividend, the stock
   is no longer lognormal. The pricer uses a close approximation in closed form, so that each point
   of the integral stays cheap.
2. **Start curve.** In each period, a formula gives a first guess of the boundary: the boundary
   without dividends, plus the effect of the next dividend. That effect has almost the same shape
   for all options. The shape depends on the time before the ex-date and, a little, on the borrow
   cost.
3. **Network.** It corrects the guess, for each period by itself. For that, it also sees some
   numbers of the next two periods. So the same few weights work for any number of dividends, of any
   size, on any date. (The first draft walked from expiry back to today and carried a few numbers
   along, see [attempts](#attempts).)
4. **Known errors.** At today's boundary, holding the put is worth exactly what exercise pays. Right
   after the first ex-date, the same holds at the boundary of that time. The pricer measures how far
   its own price is from both, and corrects it nearby (DEC-073).

**Calls** need no network. As long as the borrow cost is small, early exercise of a call only pays
just before an ex-date. So the pricer steps back from one ex-date to the one before. On each it
needs the spot above which exercise pays, and the gain from it, which is a smooth function. For SPY
at today's rates, only the last ex-date before expiry matters. Where the borrow cost alone could
make exercise pay, a classical method takes over.

**Greeks.** The pricer returns delta, gamma, theta, vega, and rho, and all five are exact
derivatives of its own price. Delta and gamma come from the formula alone, because the boundary does
not depend on the spot. For the other three, the pricer carries the effect of the date, the
volatility, and the rate through the network, the start curve, and the formula. Shifted inputs only
test that.

**No jumps.** The network is trained on a wider range than the one promised below. Between the two,
the price moves gradually from the network to a classical method. So a volatility search inside the
promised range never leaves the network, and the price does not jump at the edge. The network of
step 2 had 12 ranges with gaps between them, and its pricer switched at once. That caused the falls
that DEC-062 describes.

One gap is left here. It concerns options whose dividends are worth 70% to 100% of the interest on
the strike between two ex-dates. The volatility plays no part in it, so a volatility search never
crosses it.

### Exact form

All amounts are in units of the strike. Dividend $D_i$ falls on the ex-date $t_i$. The code is
`cpp/fast/src/dividend_*.hpp`. This table describes the pricer that passed gate 2. It differs from
the first draft in several places, which DEC-067, DEC-069, DEC-070, DEC-072, and DEC-073 list.

| Part | Form |
|---|---|
| Price of a put | European price plus $\sum_i\int e^{-ru}\,\mathbb{E}[(r-qS_u)\,1_{S_u<B(u)}]\,du$, with one integral for each period, where $B$ is the exercise boundary. This needs $q\ge0$. With a negative yield, the exercise region before an ex-date also has a lower end |
| Where a put is never exercised | In the last $\delta_i=\ln(1+D_i)/r$ years before an ex-date, because the dividend is worth more than the interest until then. If every dividend is worth more than the interest since the ex-date before it, or since today, there is no exercise at all before the last ex-date |
| Start curve, a time $y+\delta_i$ before the ex-date | $\ln B\approx\ln(L+D_i)+\varepsilon\,b(\xi,a)+\ln(1+\varepsilon t)-\varepsilon t+b_0(\tau+y+\delta_i)-b_0(\tau)$. Here $L$ is the boundary right after the ex-date, $\kappa=qL/(r-qL)$, $\delta'=\delta_i(1+\kappa)$, $\varepsilon=\sigma\sqrt{\delta'}$, $a=\kappa\varepsilon$, $\xi=(y+\delta_i)/\delta'-1$, and $t=\min(0,\xi/(a(1+\xi)))$. $b_0$ is the log-boundary without dividends, as a function of the time to expiry. The start formula of step 2 gives it at six times, and a polynomial in the fourth root of the time connects them |
| The shared shape $b(\xi,a)$ | With $\theta=1+\xi$ it solves $0=1-\theta(1-ab)+\theta H_2(b/\sqrt\theta)-\frac{a}{3}\theta^{3/2}H_3(b/\sqrt\theta)+\int_0^\theta\big[(1-ab)\Phi(d)+a\sqrt{\theta-\theta'}\,\varphi(d)\big]d\theta'$, where $d=(b(\theta')-b(\theta))/\sqrt{\theta-\theta'}$ and $H_n(x)=\mathbb{E}[\max(Z+x,0)^n]$ for a standard normal $Z$. The combination $\zeta=\xi-a(1+\xi)b$, as a function of $b$, changes little with $a$. So one curve for $a=0$ is stored, as 32 polynomials of fourth order over the place $p=\ln(1+\zeta/0.02)+0.6\,b$ |
| Correction by the network | $\sigma\sqrt{\delta_i}\,\sum_{k=0}^{4}c_kz^k$ with $z=(w+0.05)/(W+0.05)$ and $w=\ln(1+\zeta/0.02)$, where $W$ is $w$ at the beginning of the period. Before expiry, $\ln(K/B)$ gets $\sigma\sqrt t\,\sum_{k=0}^{9}c_kT_k(2x-1)$ instead, where $t$ is the time that is left, $x^2$ is $t$ as a share of the time since the last ex-date, and $T_k$ are the Chebyshev polynomials |
| Points of the integral | They are spread evenly in $p$. Gauss–Legendre points: 16 in the first period, 8 or 16 in the later ones, and 15 before expiry. With a borrow cost, a later period has 16 evenly spaced points with a corrected end, or 32 Gauss–Legendre points if it is the second one and begins almost at once. There are twice as many where the strike earns more than 2% interest in a period. For later periods with a borrow cost, another rule takes its place: the limit is 0.8% of the spot, but if the stock is $x>0$ standard deviations above the boundary at the end of the period, the interest only counts $e^{-2x}$ times. If the stock is below, exercise is almost certain until the boundary falls, and fewer points miss the edge where that begins. Close to today's boundary, the functions under the integral are steep. So the first period has 32 points within 1.5 standard deviations of it and 64 within 0.06, and a put without dividends has 32 within 0.5. The points cover the whole time in which exercise pays, even where the start curve is out of the stock's reach, because the network can lift the boundary from there. With a borrow cost, the curve has a long tail. There, the points stop where the network would have to lift the boundary by more than 3.5 units of its correction to bring it back into reach. A period is left out if the top of its boundary is more than 4 standard deviations below the stock. If the stock is close to the boundary when a period begins, the points lie closer together there. While the stock is surely below the boundary, the integral has a closed form |
| The stock after dividends | $S_u=Se^{\mu u+\sigma W_u}-\sum_jD_je^{\mu(u-t_j)+\sigma(W_u-W_{t_j})}$ with $\mu=r-q-\sigma^2/2$. Let $\ell=W_u+\sum_jb_jW_{t_j}$, where $b_j$ is dividend $j$ relative to the boundary. As $\ell$ rises, the mean of $S_u$ for that $\ell$ passes every positive level exactly once. So the chance of $S_u<B$ is one normal probability. The dividends are gathered in at most three groups for this. The European price also gets a term for the variance that is left |
| A spot of zero | In the project's dividend model, the spot stops at zero. So the formula subtracts a put with the last dividend as its strike. It also adds the exercise of a stock that is worth less than about one dividend. Both only matter for a large dividend, and otherwise they are skipped |
| Today's boundary | At today's boundary $B_0$, a put that is held is worth what exercise pays. So the pricer can measure its error there. It scales what exercise before the first ex-date earns, so that the error is gone. Above $B_0$, this part of the price is convex in the spot, and so is any multiple of it. The scale is at most 3. It goes back to one over the next $0.7\,\sigma\sqrt T$ in $\ln S$, or over $2\,\sigma\sqrt{t_1}$ if that is less. That can still bend the price a little. Up to $B_0$, a put is worth what exercise pays, or what waiting for the first ex-date is worth if that is more. Above $B_0$, it is never worth less than either |
| Waiting for the first ex-date | The formula also gives the price $F(x)$ right after the ex-date, if the stock then costs $x$. Let $b$ be the boundary at that time, and $g(x)=K-x-F(x)$. With the exact boundary, $g$ is zero up to $b$. A small error of the boundary changes that, and then the price is no longer convex in today's spot. So the pricer uses $V(x)=K-x$ up to $b$, and $V(x)=F(x)+g(b)\big(\frac{x+D_1}{b+D_1}\big)^{-c}$ above it, with $1/c=0.4\,\sigma\sqrt{t_2-t_1}$, where $t_2$ is the next ex-date or the expiry. The value of waiting is the discounted mean of $V$. There are two ways to that mean. The first one adds the mean of $V-F$ to what the formula says today. The second one adds the mean of $V-(K-x)$ to $(K+D_1)e^{-rt_1}-Se^{-qt_1}$, which is what the plan to exercise right after the ex-date in any case is worth. Both need $g$ at $b$ and at three more points on one side of it. A polynomial goes through them, and its mean has a closed form. Let $z$ be how many standard deviations $b+D_1$ is above the middle of the log of the stock right before the ex-date. The pricer takes the first way up to $z=2$, the second one from $z=2.75$ on, and only the plan from $z=4.5$ on. The plan is also the least that waiting is worth. The correction ends where today's spot is far above $b$. If $b$ is more than 1.25 strikes, which only happens far outside the range, nothing is corrected |
| Inputs of the network | 4 numbers of the option: $r\sqrt t/\sigma$, $q\sqrt t/\sigma$, $\sigma\sqrt t$, and $\sqrt t$, where $t$ is the time from the last ex-date to expiry. For each period, 10 numbers built from $r$, $q$, $\sigma$, the dividend, the length of the period, the time to expiry, and the start curve. A period also sees 5 numbers of the next one and 3 of the one after that. One hidden layer with units $\sqrt{1+x^2}$ turns them into the terms $c_k$. For a period, the inputs also count directly |

**How exact the Greeks are.** They are exact derivatives of the price, with two exceptions:

- The Greeks do not follow every point of the integrals. In the first period, the points move in
  proportion to the time in which exercise pays. In a later one, only the end of the period moves.
  How accurate an integral is depends a little on where its points lie, and the Greeks leave that
  out.
- In the first period, and for a put without dividends, gamma comes from the Black–Scholes equation,
  because that is more accurate next to the boundary. Theta comes from it everywhere, for a boundary
  that stays the same from day to day. How the network's boundary and the corrections of the last
  rows above change with the date is added as an exact derivative.

Both make the Greeks more accurate than slopes of the computed price, which contain the changing
error of the integrals. That was measured with four networks from tests, on 20,000 random puts. Far
more points changed the price by an RMSE of 1e-7 of spot, and every Greek by at most 2% of its
limit. For puts up to half a standard deviation above the boundary, it was 1.5e-7, and at most 11%.
These numbers and those of the next paragraph come from before DEC-073. Gate 3 compares all Greeks
with shifted inputs.

Two weak points are known:

- **Exercise only pays for some more hours.** Then a small error of the later periods may change a
  lot within these hours, and theta and rho take the slope of that. In the test, one of about 6,700
  puts next to the boundary stood out with every network. Its theta was off by up to 9e-6 of spot
  per day, and its rho by up to 5e-5 per percentage point. For all others, that was at most 1.4e-6
  and 1.9e-5.
- **The first ex-date is some hours away.** If the network's boundary for the time after it is too
  low, the plan to exercise then is worth more than what the pricer finds for waiting. Where the
  plan takes over, delta jumps. On 40,000 random problems, it jumped by less than 1e-5. But if the
  first ex-date is 6 hours away and the volatility is 5%, the lowest of the range, it jumped by up
  to 0.05, and the price was off by up to 5e-5 of spot. This was measured with DEC-073 and two
  networks from tests. Gate 4 reports puts shortly before an ex-date separately.

### Exploratory measurements

These come from throwaway code and from random contracts with their own seeds. No partition was
read. They are hints, not results. Errors are in millionths of the spot.

| What was tested | RMSE | Largest |
|---|---:|---:|
| Reference (integral equations) against this repository's PDE, on five hard contracts with 8 and 12 dividends | 0.02 | 0.03 |
| Formula with the exact boundary, 2,049 random prices from the promised range | 0.5 | 8 |
| The same, 382 random prices near the boundary | 0.7 | 3 |
| The same, 748 prices at the corners of the promised range | 0.7 | 11 |
| Start curve without a network, 1 to 4 dividends | 230 | 4,200 |
| The same with the best five numbers for each period, instead of a network | 0.5 | 28 |
| The same with a network of 1,231 weights, on 20,107 contracts that it was trained on | 1.9 | 80 |
| The same, on 1,394 new contracts | 5.3 | 400 |
| American calls by integrals, against the PDE | 0.02 to 0.05 | 0.18 |

The rows about the start curve and the network count only the error that comes from the boundary.

- **The accuracy looks within reach.** That network trained for 10 minutes on four cores and 25,710
  contracts. One contract causes most of its error on new ones. Without the two worst, the RMSE is
  2.2. The real training has eight times as much data.
- **The corners have to be tested.** They exposed four errors in the throwaway code. The solver
  missed part of the exercise region if the yield is above the rate. It was off by 1 millionth if
  there is no early exercise before the last ex-date. The start curve missed part of the exercise
  region if there is a borrow cost. And the formula was off by up to 77 millionths if a dividend is
  due tomorrow. All four are fixed, and gates 1 and 2 test such contracts.
- **Every dividend has to be seen.** Treating uneven dividends as equal ones gives an RMSE of 6 for
  dates like those of SPY, and 24 for a stock with uneven dividends. Ignoring the later dividends is
  far worse.
- **Speed.** A prototype with made-up weights does the same work as one price, with 16 points in
  each period. It needs 1.1 µs with one dividend, 1.8 µs with two, and 3.3 µs with four. The 24
  points that are now planned take up to half as long again. That was on the cloud session's
  machine, on which the network of step 2 takes 1.6 times as long as on the rented one.
- **Exact Greeks are cheap.** This was tried without cash dividends, with the network of step 2 and
  5,489 puts. A price took 0.29 µs, and the price with all five Greeks took 0.83 µs. With shifted
  inputs, that would be seven prices. The RMSE was 4e-5 for delta, 8e-5 for gamma per 1% move, 7e-7
  of spot for vega per volatility point, 1.2e-8 of spot for theta per day, and 2.6e-6 of spot for
  rho per percentage point. Theta from the Black–Scholes equation was off by 1.2e-6, a hundred times
  as much.
- **Outside its range a network gets worse.** At 25% beyond the edge, the network of step 2 had an
  RMSE of 0.7 to 5, and at 100% beyond it 4 to 87.

### What to expect

- **Single prices: very likely much faster than methods that start from nothing.** A classical
  method has to find the boundary first, and every step of that costs about as much as a price. We
  estimate that it takes 5 to 30 times as long. (This was wrong. The [first speed
  comparison](#first-speed-comparison) measured 2.7 times, and DEC-073 makes that less.)
- **A whole stock: probably faster, but not by much.** A classical method can find the boundary for
  a few strikes and interpolate. Then most of the time goes into the formula, which is the same for
  both. We estimate that it takes 1.3 to 5 times as long as the network. So the limit below may turn
  out to be out of reach, and the first speed comparison shows that before any training. (The
  [measurement](#whole-stock) gave 1.3 to 1.7 times for the fastest classical setting.)
- **A table that is already filled: about equal.** Both use the same formula. If the table wins, the
  report says so first.
- **Not proven: the accuracy.** The training test above had at most four dividends. [Later
  tests](#tests-of-the-training) covered the whole range, but only with the smallest network and a
  twentieth of the data.

### First speed comparison

This was measured before any training, with code that is not in the repository yet. So these are
measurements to decide by, not results. The job is the first one under [fair timing](#fair-timing):
6,000 random puts, one at a time, in random order, on one core of the cloud session. The numbers are
medians of at least 15 rounds, and a second run gave nearly the same ones. Errors are in millionths
of the spot. They come from 5,399 of the puts for the classical method, and from 544 for the PDE.

- **Network's pricer.** The network is 32 wide and has made-up weights, which does not change its
  time. A network that is 24 wide would hardly be faster, because a vector holds 16 numbers.
- **Classical method.** It is new, and it finds the boundary itself. Newton's method goes backward
  from one ex-date to the one before, and integrals carry the value along. It got the same tuning as
  the network's pricer, with the same start curve, the same fast functions, and vectors. Both still
  lack a small term for very low spots, and the errors do not count it.
- **PDE.** This is the direct solve of step 1. Only 300 of the puts were timed, and its times are the
  best of three rounds.

| Method | Time per put | Compared with the network | Price RMSE | Largest |
|---|---:|---:|---:|---:|
| Network's pricer, untrained | 0.92 µs | | | |
| Classical method | 2.47 µs | 2.7 times as long | 2.3 | 42 |
| PDE, 200 by 64 | 139 µs | 152 times | 6.2 | 58 |
| PDE, 400 by 128 | 449 µs | 489 times | 1.8 | 19 |

| Where early exercise can pay | Share of the puts | Network | Classical method | Ratio |
|---|---:|---:|---:|---:|
| No dividend before expiry | 5% | 0.15 µs | 0.34 µs | 2.3 |
| Only after the last ex-date | 37% | 0.35 µs | 0.50 µs | 1.4 |
| Also before one ex-date | 15% | 0.79 µs | 1.38 µs | 1.7 |
| Before two to four | 21% | 1.11 µs | 2.73 µs | 2.5 |
| Before five or more | 22% | 1.88 µs | 6.50 µs | 3.5 |

- **The limit of 3 times is missed.** Before the tuning, the classical method took about 4.2 times
  as long as the network's pricer. Both can probably still gain some speed. If the network turns out
  more accurate than 2.3 millionths, the classical method has to become more accurate as well. More
  steps of Newton's method do not help there: with three steps in place of two, and twice the
  points, it took 3.2 times as long as the network's pricer, and its RMSE rose to 3.7. A few
  contracts cause most of that, because the steps do not converge for them.
- **The limit for the time of one price looks reachable.** It takes well below 3 µs. The whole stock
  was measured next, see below.
- **Greeks.** The network's pricer takes about 5 µs for a price with all five exact Greeks. The
  classical method has no exact Greeks yet, and with shifted inputs it would need seven prices, or
  about 17 µs. With exact ones, it would be much closer.

**The network's pricer became slower after this** (DEC-073). On the same machine, a price now takes
1.4 µs instead of 1.0 µs, and with all Greeks 3.7 µs instead of 2.4 µs. These are medians of 11
rounds, with the pricer of the repository. So it is probably 1.7 to 1.8 times as fast as the
classical method for single prices, and no longer 2.7 times.

### Whole stock

This was also measured before any training, with code that is not in the repository yet. The job is
the second one under [fair timing](#fair-timing). There are three made-up stocks: an index that pays
0.28% of the spot every quarter, a stock that pays 0.15%, and one that pays 0.2% and costs 0.5% a
year to borrow. Each has 30 expiries between one day and three years. Each expiry has 83 strikes
with a put and a call, so a stock has 4,980 options. The volatilities come from a smile. Everything
is computed anew in every pass, on one core of the cloud session. The times are medians of 100
rounds in random order. A second run gave nearly the same ones, and the ratios moved by at most one
percentage point.

- **Both methods share most of the work.** They price the puts of an expiry at 16 strikes side by
  side. A polynomial through these prices gives the puts at the listed strikes, up to the first one
  that is exercised today. The calls and the European prices are the same code, too.
- **Only the boundary is found differently.** The network, or Newton's method, finds it at three of
  the 16 strikes. For the Greeks, its derivatives are found at two of them. Newton's method starts
  from the solution at the strike above, so it needs one or two steps there.
- **The network has made-up weights.** After it has run, an accurate boundary that was stored before
  replaces its result. So the time is that of a trained network, but the error is only the one of the
  rest of the pricer. The error of a trained network comes on top.

| Time for 4,980 options, in µs | Index | Low dividend | Borrow cost | Price RMSE of the puts | Largest |
|---|---:|---:|---:|---:|---:|
| **Prices alone** | | | | | |
| Network, 32 wide | 208 | 210 | 322 | 1.3 | 12 |
| Network, 48 wide | 211 | 213 | 327 | 1.3 | 12 |
| Network, 96 wide | 222 | 224 | 334 | 1.3 | 12 |
| Classical, one step | 350 | 360 | 502 | 2.8 | 45 |
| Classical, two steps | 373 | 385 | 532 | 1.4 | 13 |
| **With all Greeks** | | | | | |
| Network, 32 wide | 467 | 476 | 696 | 1.3 | 12 |
| Network, 48 wide | 470 | 477 | 700 | 1.3 | 12 |
| Network, 96 wide | 500 | 511 | 725 | 1.3 | 12 |
| Classical, one step | 683 | 700 | 961 | 2.8 | 45 |
| Classical, two steps | 701 | 729 | 997 | 1.4 | 12 |

Errors are in millionths of the spot, against the solver of the training prices, on every sixth
strike.

- **The limit of 80% holds in every case.** Against the fastest classical setting, the network's
  pricer needs 58% to 67% of the time for the prices, and 68% to 76% with all Greeks. If the trained
  network is more accurate than 2.8 millionths, the classical method needs two steps, and the
  network's pricer needs 54% to 63% and 65% to 74% of its time.
- **The width of the network hardly matters.** 96 units take 4% to 7% longer than 32. So accuracy can
  decide between the networks.
- **The Greeks are accurate enough** with the stored boundary. The RMSE over the three stocks is 0.3
  for delta, 0.13 for gamma, and 0.65 for vega, all in units of 1e-4. It is 0.7e-5 for rho and 0.1e-6
  for theta. For the calls, rho has the largest error with 0.4e-5, and the price is off by 0.5
  millionths.
- **The other rivals are far behind or cannot win.** A table for one stock has to be filled again
  after the rates have changed. It needs at least two volatilities for every strike, so it needs at
  least twice as many solutions as the classical method above. A PDE needs about 0.4 ms for one
  strike of one expiry. Even if one solution for each expiry were enough, that is 12 ms, or more than
  20 times as long as the classical method for prices alone. These two are estimates. The official
  speed test measures them.

**All of this was measured before DEC-073,** which makes the network's pricer slower. So it has to
be measured again. These estimates come from the prototype and two small trained networks:

- **Without the new rule for waiting,** the time stays about the same. The rule only counts for 10%
  to 16% of these puts. Without it, the RMSE of all puts that are held was between 0.5e-6 and 1.1e-6
  of spot, and with it between 0.4e-6 and 0.7e-6. Prices along the strikes are then not sure to be
  convex to 1e-6.
- **With the rule for the two highest strikes of each expiry,** the network's pricer would need about
  64% to 70% of the time of the fastest classical method for the prices, and 79% to 81% with all
  Greeks. The limit is 80%.

The official speed test repeats all of this on the rented machine, with the trained network.

## In scope

1. **The reference in C++**, in `cpp/fast/`: a solver for the integral equations, checked against
   the PDE.
2. **The pricer in C++**: puts, calls, the five Greeks, the model file, and the gradual change at
   the edge of the range. It also prices options without a dividend before expiry.
3. **Its rivals**, described under [fair timing](#fair-timing).
4. **The dataset** `american-dividend-v1` with its generator and manifest.
5. **The training code** with MLflow, and a data loader that refuses the final set.
6. **The attempts** listed below, each recorded in Git.
7. **Shape checks**, with a test of both sides of every switch.
8. **The benchmark report and chart**, with the memory each method needs, the break-even count, and
   the error outside the trained range.
9. **The program for the final evaluation.** The project owner runs it, once.

## Out of scope

- Market data (step 4), and the inversion and volatility surface (step 5).
- Dividends that are uncertain or depend on the spot, and rates or volatilities that change over
  time.
- Negative borrow costs, and those above half the rate. A classical method prices these.
- A network for calls.
- Any change to an existing engine, contract, dataset, or frozen result. The network of step 2 stays
  as it is.

## Predeclared conventions

### Open values

The project owner approved all of these (DEC-063).

| Range | Promised | Trained |
|---|---|---|
| Volatility | 5% to 100% | 4% to 125% |
| Time to expiry | 1 day to 3 years | up to 3.5 years |
| $\sigma\sqrt{T}$ | up to 1 | up to 1.2 |
| Rate | 0.5% to 8% | 0.25% to 10% |
| Borrow cost | 0 to half the rate | 0 to 60% of the rate |
| Number of dividends before expiry | 0 to 12 | 0 to 14 |
| One dividend, relative to the strike | 0.05% to 3% | 0.03% to 3.5% |
| All dividends together, relative to the spot | up to 10%, and up to $e^{-3\sigma\sqrt{T}}$ | up to 12% |
| Every dividend but the first, relative to the interest on the strike since the ex-date before it | up to 70% | up to 80% |
| Or instead: every dividend, relative to the interest on the strike since the ex-date before it or since today | over 100% | needs no training |
| Spot | 50% to 200% of the strike | not an input |
| Calls only: what the borrow cost alone makes early exercise worth, by a bound in closed form | at most 1e-7 of the spot | no network |

**Changed before any training (DEC-069, DEC-071).** For small dividends, both ranges count the
interest *less the borrow cost*: what the strike earns since the ex-date before, less what it costs
to borrow a stock that is worth the strike. That is what early exercise earns there. If a dividend
takes most of it, exercise only pays for moments, and a network learns that poorly. The change took
2.6% of the random problems out of the promised range, all with a borrow cost. They go to the
classical method, like the others in the gap.

Errors in the price, vega, theta, and rho are divided by the spot, as section 3 of the roadmap says.

| Largest error allowed | All contracts | Near the boundary |
|---|---:|---:|
| Price, RMSE | 3e-6, aim for 1e-6 | 1e-5, aim for 3e-6 |
| Price, 99th percentile | 1.5e-5 | 5e-5 |
| Price, largest in the sample | 1e-4 | 1e-4 |
| Delta, RMSE | 1e-4 | 3e-4 |
| Gamma, as the change of delta for a move of 1%, RMSE | 3e-4 | reported |
| Vega, RMSE | 2e-4 | 5e-4 |
| Theta, per day, RMSE | 1e-6 | reported |
| Rho, per percentage point, RMSE | 1e-5 | reported |

| Value | Setting |
|---|---|
| Time for one price without Greeks, on one core | At most 3 µs on average |
| Speed for single prices | At least 3 times as fast as the fastest method that starts from nothing and is at least as accurate. **Missed before any training, and no longer decides (DEC-065)** |
| Speed for a whole stock with new rates | At most 80% of the time of every other method that is at least as accurate, with all its preparation |
| Machine for the speed test | `CPU-TURIN.360V.1440G` at Verda, as in step 2 |
| Number of attempts | 10 |
| Time per attempt | At most 2 hours on 90 virtual cores, so four fit on the machine at the same time |
| Early stop | After attempts 1 to 4, if none has a price RMSE of 6e-6 or better on `validation`, twice the limit |
| Material shape violation | More than 1e-6 of spot |
| Rented machine | About 6 hours in two or three rentals, for about €9 before VAT. With all reserve attempts it would be about 8 hours and €12. The project owner approves and starts each rental |

Where the values come from:

- **Price, delta, and vega** have the limits of step 2. The volatility surface needs them.
- **Gamma and rho** may be about four times as far off as the network of step 2 was without
  dividends. **Theta** gets more room than that, because a price can change within days before an
  ex-date. On SPY at \$650, the limits for theta and rho are 0.07 and 0.7 cents.
- **The range** covers SPY at a rate of 4%, for every strike between 50% and 200% of the spot. It
  leaves a gap for stocks: dividends worth 70% to 100% of the interest, and mixtures of small and
  large ones. There, exercise only pays for a short time after some ex-dates, and the start curve is
  poor. The pricer uses the classical method for them and says so. The report shows how many
  contracts of typical US stocks that concerns. Reserve attempts may close the gap.
- **$e^{-3\sigma\sqrt{T}}$** is where the zero floor of the spot starts to matter if the dividends
  are spread over the time to expiry. In a test, it changed such prices by at most 2e-7 of spot
  below this limit. A later test found that one dividend of 3% shortly before expiry changes them by
  up to 2e-5 inside the range (DEC-064).
- **3 µs** is the target of the roadmap.
- **Three times as fast** is a clear advantage. If the network cannot reach it, the classical method
  is the better choice, because it needs no training. That was the reasoning before the measurement.
  The network's pricer then reached 2.7 times. The project owner kept the limit, counts it as
  missed, and decided that the next one decides (DEC-065).
- **80% of the time** for a whole stock only says that the network has to win. A classical method
  can share its work between strikes there, so the advantage is smaller. The volatility surface of
  step 5 needs this job.

**Which contracts count.** Every limit holds for the promised range, and `validation`, both
holdouts, and `final` contain nothing else. `stress` lies in the margin around it and in the gap.
Its errors are reported, without a limit.

**Near the boundary** means the puts of the same partition that may be exercised today, each at one
more spot. In $\ln S$, that spot lies a random 0 to 0.5 times $\sigma\sqrt{T}$ above today's
boundary. It has labels of its own.

### Shape and switches

The rules of step 2 hold again: along lines in the spot and in the volatility, a price may move the
wrong way by at most 1e-6 of spot. Two things change, because the test of step 2 missed the falls at
its switches (DEC-062):

- **Finer lines.** The volatility moves in steps of 0.25 points, not 0.75.
- **Every switch has its own test.** The report lists every place where the pricer changes its way
  of computing: the edges of the range, the change between exercising and holding, periods with and
  without exercise, and dates on which a call may be exercised. For each one that the spot or the
  volatility can cross, 2,000 random contracts are placed on it. There, both ways have to agree to
  1e-6 of spot. On a line across it, with steps of 0.05 volatility points or as fine in the spot, a
  price may move the wrong way by at most as much. For the other switches, such as the gap in the
  dividends, the report shows how far both ways differ.

**Changed after a test (DEC-075, DEC-077): another rule for the edges of the range.** There the
pricer does not jump from the network to the PDE. It mixes both prices, with shares that change
gradually. Network and PDE cannot agree to 1e-6 of spot there, because gate 4 allows the network
larger errors than that. So gate 6 asks for this at each edge:

- The price that the pricer returns right before the edge and the one right behind it agree to 1e-6.
- On a line across the whole stretch on which both prices are mixed, no price moves the wrong way by
  more than 1e-6.
- Network and PDE differ by at most what gate 4 allows for the price next to the exercise boundary:
  an RMSE of 1e-5, 5e-5 for 99 of 100 puts, and never more than 1e-4.

This rule came after a test with a small network, which passes it only just: its largest difference
was 9.8e-5 (DEC-076). The project owner knew that and approved the rule, before gate 6 had judged a
trained network.

Everything that makes up one Greek comes from the same side of a switch.

`configs/american_dividend_evaluation_v1.toml` has the numbers of lines, options, and steps.

### Attempts

An attempt is one training run, or one weight edit together with its comparison.

| No. | Design | Weights | Purpose |
|---|---|---:|---|
| 1 | Start curve and network, 24 wide, carries 4 numbers | about 1,300 | The fastest version |
| 2 | The same, 48 wide, carries 6 numbers | about 2,500 | More accuracy for a little more time |
| 3 | The same, 96 wide, carries 8 numbers | about 5,000 | The most accuracy |
| 4 | Plain network that reads the dividends one by one and returns the value of early exercise | under 10,000 | Control: is the formula necessary? |
| 5, 6 | The best design so far, with two other seeds | | Was the result luck? |
| 7–10 | Reserve | | The reason is recorded before the run |

**Changed before any training (DEC-067, DEC-071).** These designs replace the first four:

| No. | Design | Weights | Purpose |
|---|---|---:|---|
| 1 | Start curve and network, 32 wide. Each period sees numbers of the next two | 1,481 | The fastest version |
| 2 | The same, 48 wide | 2,169 | More accuracy for a little more time |
| 3 | The same, 96 wide | 4,233 | The most accuracy |
| 4 | Plain network that reads the dividends one by one, remembers 32 numbers, and has two more layers of 38 | 4,207 | Control: is the formula necessary? |

- **Why no memory** in attempts 1 to 3: the correction of a period depends mostly on the period
  itself and on the level after its ex-date, and the start curve already carries that level from one
  period to the next. In a short exploratory training, a memory gave no better result.
- **Why these widths:** a vector holds 16 numbers, so 24 units take as long as 32.
- **Before expiry,** the network returns the ten terms of a polynomial instead of the values at the
  points of the integral, so the boundary stays smooth.
- **The control** has about as many weights as attempt 3, and the same data, goal, method, and time.
  It returns what early exercise adds to the European price, as a share of the interest on the
  strike until expiry. Early exercise can never be worth more than that.

- **Speed comes first.** The time of the pricer does not depend on the values of its weights. So it
  is compared with all rivals before anything is trained and before any machine is rented. If the
  speed limit for a whole stock is out of reach, the network is dropped (DEC-065).
- **Record.** As in step 2, an append-only file in Git records when each attempt starts and ends,
  with its configuration, seed, commit, training rows, and result. MLflow shows the training curves
  beside it. If the two disagree, the file in Git counts. MLflow is installed separately, because
  `pyproject.toml` is locked. The training does not need it: it writes its curves to a file, and
  `scripts/log_american_dividend_attempts.py` puts the record and these files into MLflow, as often
  as one likes.
- **Choice.** Only `validation` decides. Among the networks that pass gates 4 to 6, the fastest
  wins. If two are within 10% in time, the more accurate one wins.
- **Holdouts.** `holdout_1` is for checks along the way, and every use is logged. `holdout_2` is
  opened once, for the chosen network.
- **Tests of the code** use at most 10,000 random contracts of their own and take minutes at most.
  They are not attempts, and no choice may rest on them. The project owner approved [one
  exception](#tests-of-the-training).

### Results of the attempts

Attempts 1 to 4 ran at the same time on 2 January 2027, each on 90 virtual cores of an AMD EPYC
9655. These are RMSEs in millionths of the spot, for the step with the smallest price error on
`validation`:

| No. | Minutes | Step | Price, `train` | Price, `validation` | Delta, `validation` |
|---|---:|---:|---:|---:|---:|
| 1 | 24 | 77 of 114 | 1.37 | 0.93 | 19 |
| 2 | 39 | 103 of 140 | 1.11 | 0.74 | 19 |
| 3 | 71 | 83 of 96 | 0.81 | 0.59 | 54 |
| 4, the control | 114 | 34 of 194 | 119 | 733 | 3,370 |

- **The limit** for the price is 3, and for delta 100. The early stop needs a network with at most 6
  on `validation`, so it does not apply.
- **`train` covers a wider range** than `validation`, with harder problems. So the errors of the first
  three are larger there.
- **Why they ended.** The loss of the first three did not get smaller any more. The control used all
  of its time.
- **The control learned its own problems, but not the others.** After its last step, its error on
  `train` was down to 9.2, and the one on `validation` was up to 2,196.
- **Files.** `cpp/fast/models/american-dividend-network-v1-attempts/` has the networks,
  `docs/american-dividend-attempts.jsonl` the record, and `docs/american-dividend-dataset.json` the
  digest of every file of the dataset.

#### All errors on `validation`

This is gate 4: 80,000 puts from 10,000 problems, and 4,069 more next to the exercise boundary. Each
error is an RMSE if the row does not say anything else. **Networks 1 to 3 pass, and the control
fails** (DEC-076).

| | Limit | 1 | 2 | 3 | 4, the control |
|---|---:|---:|---:|---:|---:|
| Price | 3e-6 | 9.3e-7 | 7.4e-7 | 5.9e-7 | 7.3e-4 |
| Price, 99th percentile | 1.5e-5 | 4.2e-6 | 3.1e-6 | 2.3e-6 | 3.3e-3 |
| Price, largest | 1e-4 | 5.1e-5 | 2.9e-5 | 4.6e-5 | 1.6e-2 |
| Delta | 1e-4 | 1.9e-5 | 1.8e-5 | 5.4e-5 | 3.4e-3 |
| Gamma, for a move of 1% | 3e-4 | 4.0e-5 | 8.9e-5 | 8.5e-5 | 2.6e-3 |
| Vega | 2e-4 | 2.4e-5 | 2.4e-5 | 7.1e-5 | 6.4e-3 |
| Theta, per day | 1e-6 | 1.9e-7 | 1.8e-7 | 1.9e-7 | 1.2e-5 |
| Rho, per percentage point | 1e-5 | 6.7e-6 | 6.7e-6 | 6.9e-6 | 8.3e-4 |
| Share of puts that disagree about exercise | 1e-3 | 1.0e-4 | 1.1e-4 | 7.5e-5 | 5.6e-3 |
| *Near the boundary:* price | 1e-5 | 2.5e-6 | 1.9e-6 | 1.6e-6 | 1.2e-4 |
| Price, 99th percentile | 5e-5 | 9.3e-6 | 7.0e-6 | 5.9e-6 | 4.5e-4 |
| Price, largest | 1e-4 | 4.8e-5 | 2.4e-5 | 4.4e-5 | 2.5e-3 |
| Delta | 3e-4 | 1.0e-4 | 9.4e-5 | 8.5e-5 | 8.8e-3 |
| Vega | 5e-4 | 1.3e-4 | 1.6e-4 | 1.4e-4 | 9.7e-3 |

- **Calls** need no network, so they are the same for all. On 8,825 calls, every error is at most 8%
  of its limit. The price has an RMSE of 2.4e-8 and a largest error of 4.8e-7. For the other 1,175,
  the borrow cost alone may make early exercise worth it, and the PDE prices them.
- **Next to the boundary,** delta and vega were the main risk. The best test with a twentieth of the
  data missed both limits there. Now they are at 35% or less of them.
- **Rho** comes closest to its limit, because of a [handful of puts](#errors).
- **The labels are exact enough.** On 4,000 of these puts, they differ from the finer solution of
  the integral equations by an RMSE of 2e-14, and on 500 from the PDE by 2.2e-8. So measured
  against the PDE, the errors of the networks would be almost the same. For calls, the labels differ
  from the reference by 2.3e-8.
- **Where the errors are.** They grow with the number of dividends and with the time to expiry. For
  the third network, the RMSE of the price is 1.8e-7 without dividends, 4.6e-7 with one, and 1.2e-6
  with nine or more. It is 2e-7 for puts that expire within three months, and 8.6e-7 for more than a
  year. Shortly before an ex-date, they are smaller: 3.3e-7 within a week.

### Dataset and training

- **Partitions.** `train` has 200,000 problems from the trained range. `validation`, both holdouts,
  and `final` have 10,000 each from the promised range, and `stress` has 2,000 around it. A problem
  is everything but the spot, and each is priced at 8 random spots.
- **Strata.** Half of the problems come from the whole range. A fifth look like an index, a fifth
  like stocks with monthly to yearly and uneven dividends, and a tenth expire within 60 days.
  `configs/american_dividend_v1.toml` defines them for the promised range. In `train`, every end of a
  stratum that is also an end of the promised range moves on to the end of the trained range
  (`configs/american_dividend_dataset_v1.toml`). Half of `stress` lies in the margin between the two
  ranges. In the other half, the dividends are 60% to 130% of the interest.
- **Generator.** `scripts/generate_american_dividend_dataset.py` writes the dataset, and the files
  are the same on every machine. If the solver cannot price a problem accurately, another random one
  takes its place, and the row says so. In tests of the code that was 1 of 6,600. The report says how
  many there are in each partition.
- **Labels of puts** come from the integral equations: price and delta, and all Greeks for the
  partitions that are not for training.
- **Labels of calls** come from the PDE with 1,600 intervals, with all Greeks, at one spot for each
  problem. No training needs them. Gamma comes from the delta at four spots close by, and theta from
  the Black–Scholes equation. On 100 random calls, they differed from labels with 6,400 intervals by
  an RMSE of at most 6% of each limit.
- **Goal.** The mean of the squared errors in price and delta at the 8 spots, each divided by its
  limit. The other Greeks are not trained on, only measured.
- **Method.** Adam first, then second-order steps, in double precision. The step with the lowest
  price RMSE on `validation` is kept.

**Changed before any training (DEC-068 to DEC-073).** The training works like this:

- **Every error is measured after the whole C++ pricer,** with its rounding, its points, and all its
  corrections. The pricer also says how each price and delta reacts to every number that the network
  returns. So the training needs no labels of the boundary.
- **Second-order steps from the beginning, without Adam.** Each step uses all 200,000 problems. It
  finds the change of all weights that makes the squared errors smallest, if the errors were linear
  in the weights. A damping term keeps it close enough for that, and gets smaller or larger as
  needed. A second term follows how the errors bend along the step (Transtrum and Sethna, 2012), if
  that lowers the goal. Then the step is corrected up to five times for the errors at its end. That
  uses the same derivatives, which take most of the time. A step may raise the goal by no more than
  rounding errors do. The network starts with corrections of zero, so its first prices are those of
  the start curve.
- **Outliers count less.** The root of a problem's mean squared error, in units of the limits, is
  its size. Far below 10, a problem counts as in the goal above. Above it, its weight falls. A few
  problems at the edge of the trained range would otherwise steer the whole network.
- **Two rules for puts next to today's boundary**, because delta jumps there. If the label holds a
  put, the training holds it too, even if the network's boundary is too high. Otherwise the put
  would teach nothing. If the label exercises a put, its delta does not count. After every step, the
  errors on `validation` are measured without these rules, so they show what the rules hide.
- **Ripples cost something.** Terms of a high degree $k$ give the boundary ripples. Prices and
  deltas hardly show them, but gamma does. So the goal grows a little with the squares of the
  weights that lead straight to such terms, times $k^4$.
- **An early end.** An attempt ends before its time is over if its last 40 steps together lowered
  the goal by less than 1%, or if no step lowers it any more. The record says why each one ended.
- **All attempts have the same settings,** which `configs/american_dividend_network_v1.toml` holds,
  and at most 1.9 hours each. The control makes fewer steps in that time. So the report shows the
  steps and the training curve of every attempt.

### Tests of the training

These settings, the units of the network, and the edge of the range come from tests of the code,
although no choice may rest on such tests. The project owner knew that and approved the exception
(DEC-071). The better steps of DEC-072 and the finished prices of DEC-073 came later and were
approved as well (DEC-074). All settings are the same for every attempt, and no choice between
networks rests on these tests.

The tests trained the smallest network on 10,000 random problems, a twentieth of the real dataset,
for 40 to 100 steps. This table shows its errors on 10,000 other problems from the promised range.
Prices are in millionths of the spot. Neither set belongs to a partition.

| Changes so far | Price RMSE | 99th percentile | Largest | Delta RMSE |
|---|---:|---:|---:|---:|
| None, on the wider range | 16.0 | 24 | 3,474 | 2.3e-4 |
| The range counts the interest less the borrow cost | 5.8 | 21 | 300 | 1.9e-4 |
| Units $\sqrt{1+x^2}$ instead of $x/\sqrt{1+x^2}$ | 4.1 | 16 | 190 | 1.3e-4 |
| Rounding errors and the two rules for puts next to the boundary | 3.6 | 13 | 193 | 1.1e-4 |
| The penalty for ripples | 3.5 | 13 | 200 | 1.4e-4 |
| The corrections of DEC-072 | 2.9 | 11 | 188 | 1.3e-4 |
| The finished prices of DEC-073 | 1.4 | 5.4 | 66 | 4.9e-5 |

- **The last network is the first one within all limits of this table,** 3, 15, and 100 millionths
  and 1e-4. On the problems of its own training that lie in the promised range, the RMSE was 0.8 and
  the largest error 16. With 20 times as much data, the errors on new problems should come closer to
  these, but those on the training problems may rise.
- **The largest error is still a risk.** On 192,000 more prices, it was 141, and the RMSE was 1.6.
  The large errors that are left mostly have many small dividends at a high rate, or one that is
  almost as large as the interest.
- **Next to the boundary, delta and vega still miss their limits.** On 4,106 puts, their RMSEs were
  6.5e-4 and 7.1e-4, and the limits are 3e-4 and 5e-4. A single put caused three quarters of the
  squared error of delta: its label holds it, but the boundary of the network is a little too high.
  On the problems of its own training, the RMSE of delta was 2.4e-4.
- **The other Greeks** keep their limits. On 10,000 random puts, the RMSE of gamma, vega, theta, and
  rho was between 11% and 42% of each limit.
- **The penalty is for gamma.** Where the labels and the network agree on exercise, its RMSE fell
  from 6.6e-4 to 2.0e-4 when it came in. The limit is 3e-4.
- **Tried and dropped**, because the RMSE on other problems got worse: a size of 100 for outliers
  (7.3 against 4.9), a penalty that is ten times as strong (4.1 against 3.5), and another input for
  the borrow cost together with better first guesses of the start curve (4.5 against 4.1). The first
  comparison was made with the old units.

### Errors

- All errors are those of the C++ pricer, for puts and calls separately and together.
- **Changed before any training (DEC-069 to DEC-071): which puts count for gamma.** At the
  exercise boundary, gamma jumps from its full size to zero. If the labels hold a put and the pricer
  exercises it, or the other way round, the error is the whole gamma, although both prices are
  almost the same. To keep the limit of 3e-4 with these puts, a method would have to know the
  boundary to less than a thousandth of a standard deviation on average.
  - **The rule.** Gamma only counts where the labels and the pricer agree whether a put is
    exercised, which means that its price is exactly its exercise value. They may disagree for at
    most 0.1% of the puts. That many disagree if the boundary is off by about 0.02 standard
    deviations on average. So a wrong boundary cannot hide behind this rule.
  - **What the report shows.** How many puts are left out, how far their prices are off, and the
    RMSE with them. Every other limit counts all puts.
  - **What a test gave.** On 15,544 random puts, the small trained network disagreed for 3. With
    them, its RMSE was 1.6e-3, and without them 2.0e-4.
- **Changed after gate 4, and before any holdout was opened (DEC-076, DEC-077): which options count
  for rho.** In each group that is judged, the 0.1% of the options with the largest errors of rho do
  not count toward its limit. The report also shows the error with them. At some points, rho itself
  jumps: where exercising after one ex-date is worth exactly as much as waiting for the next one, or
  where the network exercises a put that the labels hold. On `validation`, the RMSE of the first
  network is 6.7e-6, 1.1e-6 without the worst ten puts, and 7.5e-7 with this rule. All three
  networks keep the limit without it, too. But with other random puts, 5% to 6% of such sets would
  miss it.
- **Reference.** A subset fixed in advance is priced once more: puts by the solver of the labels at
  a finer setting, and calls by the PDE on a grid that is eight times as fine, with their delta only
  (DEC-075). Refining both further shows that they are at least three times as accurate as the
  labels, and the PDE confirms the one for puts. `configs/american_dividend_evaluation_v1.toml` has
  the settings.
- **PDE.** The labels, the formula, and the classical rival use the same integral equations. So on
  the final set the PDE prices every put once more, at one of its spots. The limits hold against the
  labels, and the report shows the differences between network, labels, and PDE.
- The report has every measure of roadmap section 3. It also shows the errors by number, size, and
  spacing of the dividends.
- The error outside the trained range is shown at 10%, 25%, 50%, and 100% beyond each edge, for the
  network alone, without the classical method.

### Fair timing

The rules of step 2 hold again: one program, the same compiler flags, one core, random order, at
least five rounds, and every rival gets the speedups that the network's pricer has. Each one returns
its Greeks in the cheapest way that it allows: exact derivatives where they are possible, and
shifted inputs otherwise. The rivals are:

- **Integral equations**, written like ALO. They use the formula and the start curve of the
  network's pricer, and find the boundary by iteration. This is our own version. Two authors of ALO,
  Andersen and Lake, gave a talk called "Fast option pricing with discrete dividends" ([cited in
  this paper](https://arxiv.org/abs/2510.18159)), but we found no public text or timings.
- **The same, shared between strikes.** It finds the boundary for a few strikes of each expiry and
  interpolates for the others. The network may do this too.
- **A table for one stock.** For every expiry, it holds the boundary on a grid of strikes and
  volatilities. The fastest classical method fills it. It stays valid when only the spot or a
  volatility changes. Rho also needs a second table, for the effect of the rate on the boundary.
- **The PDE** with a direct solve, on several grids and extrapolated, and the project's own PDE,
  unchanged. The project's own tree cannot price cash dividends.
- **A tree** that interpolates on each ex-date, smoothed and extrapolated.
- **The start curve alone**, without a network.

There are three jobs, each with the price alone and with all Greeks:

1. **Single prices.** Random puts from the index and stock strata of `validation`, with nothing
   prepared. The report also shows the time for each number of dividends.
2. **A whole stock.** About 5,000 puts and calls with 30 expiries, after the rates have changed.
   Every option has its own volatility, from a smooth smile. All preparation counts, such as filling
   the table.
3. **The same with everything prepared.** This job has no limit. The report shows it first.

Calls take the same time in every method that uses the formula, because all of them share that code.

## Acceptance gates

1. **Labels.** On 2,000 problems from no partition, at 2 spots each, a quarter of them at the
   corners of the promised range:
   - The labels of puts differ from the reference by an RMSE of at most 3e-8.
   - They differ from the PDE by an RMSE of at most 1e-7, and never by more than 1e-6. The two
     finest grids of the PDE agree as well as that, for puts and for calls.
   - For every Greek, labels and PDE differ by an RMSE of at most a tenth of its limit. The PDE gets
     its Greeks from shifted inputs, and the labels are shifted by as much here, because some Greeks
     jump at the exercise boundary (DEC-064). For calls, two grids of the PDE are compared.
2. **Formula.** On the same problems, with the exact boundary in place of the network, the price has
   an RMSE of at most 1e-6, and 2e-6 near the boundary. This is checked before any training.
3. **Model file and Greeks.** On the test vectors, C++ and Python agree within the tolerances of
   step 2. The loader refuses a file that was changed. On 2,000 random contracts, every exact Greek
   agrees with shifted inputs, with an RMSE of at most a tenth of its limit.
   - These are puts from the promised range that belong to no partition, and that the network does
     not exercise today.
   - Shifted inputs suffer from rounding, and from kinks nearby. So a slope comes from a polynomial
     through 33 prices around the put, and the fit also gives its standard error. If that is above
     30% of the RMSE that is allowed, the average of the exact Greek over a window around the put is
     compared with the change of the price instead. At most 2% of the puts may need that for a
     Greek, and the report lists them.
   - Few random puts are close to the boundary, so their RMSE could hide an error there. That is why
     1,000 more puts lie up to half a standard deviation above the network's boundary. There, 30% of
     each limit is allowed. For delta, that is a tenth of its limit near the boundary. Any number of
     these puts may need the average, because there are many kinks. The control has no boundary, so
     it skips this part.
   - If a put is exercised in every window, nothing can be compared. That may happen for at most 1%
     of the puts.
   - If every dividend is worth a little more than the interest, shifted inputs can carry the put
     into the gap for which the network has no price. Such random puts are left out before anything
     is compared (DEC-073). That may happen for at most 2% of them, and the report has their share.
4. **Accuracy.** On `validation`, the pricer meets every error limit, for puts and for calls.
5. **Speed.** It meets the limit for the time of one price and the one for a whole stock. The latter
   also has to hold with all Greeks. The report shows the comparison for single prices too, and says
   that its limit was missed (DEC-065).
6. **Shape.** It has no material shape violation, also at the switches.
7. **Second holdout.** On `holdout_2`, opened once after gates 4 to 6 have passed, the chosen
   network meets every error limit.
8. **Final set.** It meets every error limit for all contracts, in one evaluation that the project
   owner starts.
9. **Code.** `./scripts/check.sh` and CI pass, and no locked file has changed.

If gate 1, 2, 3, or 9 fails, fix the cause. If no attempt passes gates 4 to 6, or the chosen network
fails gate 7, the result is a no-go, and the final set stays closed. Never loosen a gate after
seeing a result.

**Passed so far.** [The record](../../american-dividend-attempts.jsonl) has every number.

| Gate | What was compared | RMSE | Limit |
|---|---|---:|---:|
| 1 | 4,000 labels of puts with the PDE | 6.0e-9 | 1e-7 |
| 2 | 3,636 prices of the formula with the reference | 2.7e-7 | 1e-6 |
| 2 | 653 more prices, near the boundary | 4.9e-7 | 2e-6 |
| 3 | Prices of each model file in C++ with those of the training | 2.4e-8 or less | 5e-7 |
| 4 | Networks 1 to 3: 80,000 puts of `validation` with their labels | 5.9e-7 to 9.3e-7 | 3e-6 |

## A change to the roadmap

Section 13 of the roadmap said that the labels and the reference come from the PDE. This plan keeps
that for calls. For puts, it takes both from integral equations, and the PDE confirms them. The
reason is the training: it needs the exercise boundary and the reaction of the price to it, and the
PDE does not give them. Both methods need about 0.1 s for each contract. Task 9C-C2b2 (DEC-029),
which was to make PDE labels at this scale, is then not needed.

The project owner approved this change (DEC-063), and section 13 now says so. The roadmap may still
change on this branch, because it has not reached `main`.

## Run protocol

| Run | Where | Expected time |
|---|---|---|
| Gates 1 and 2, and the first speed comparison | Cloud session, 4 cores | About 2 hours |
| Dataset | Rented machine | About 10 minutes. In the cloud session it would take about 7 hours |
| Attempts 1 to 4, at the same time | Rented machine | At most 2 hours |
| Attempts 5 and 6, with up to two of the reserve | Rented machine | At most 2 hours |
| The rest of the reserve, if needed | Rented machine | At most 2 hours |
| Speed test | Rented machine | About 1 hour |
| Final evaluation | Codespace of the project owner | About 2 hours |

1. The order is: reference and gate 1; pricer and gate 2; rivals and the first speed comparison;
   generator; training code; first rental; reserve attempts; speed, shape, and choice; `holdout_2`;
   reviews; final evaluation.
2. `scripts/verda_training.py` runs on the project owner's computer. It rents the machine, watches
   it, and deletes it. About every minute, it copies the training states, the record, and the
   training curves to that computer. A stopped run continues from there, and the project owner can
   watch the training in MLflow. `scripts/rented_training.py` runs on the machine, and names the
   attempts of the rental.
   - The machine works with the commit that the project owner's computer has.
   - An attempt that fails starts again from its saved state, at most three times in all, and the
     others go on.
   - If its code has to be corrected, the attempt goes on with the time that it has left, and the
     record says what was wrong. The corrected code measures the saved weights again, because the
     errors that the old code found may be wrong. Its design, its seed, and the settings never
     change.
   - The record of a rental continues the one in Git. So until it is in Git, nobody adds anything
     else to it, and the configurations do not change.
3. The first rental writes every partition in one run, with the manifest. Later, each machine builds
   the partitions it needs from the configuration and compares them with the manifest. `final` is
   then only built for the final evaluation. It is never copied, and nothing else opens it.
4. **The final evaluation** is one command that the project owner types, once. As in step 2, it
   refuses to start unless gates 1 to 7 are recorded as passed for exactly this model file, and it
   pushes a record of its start before it opens the final set.

## Artifact policy

- **Committed:** code, configurations, the record of attempts, the model files of all attempts, and
  a compact report with its chart. A script freezes the report after the project owner has reviewed
  it.
- **Never committed:** datasets, saved training states, the database of MLflow, and raw logs.

## Review requirements

`code-reviewer` for the C++ and the training code, and `numerical-reviewer` for the method, the
gates, and the comparison. Both are preliminary. Accepting the result needs a fresh top-level
session, as described in [../../agent-system.md](../../agent-system.md).

## Stop conditions

- Gate 1 or gate 2 fails, and the cause cannot be found.
- The speed limit for a whole stock is out of reach before any training. The network is then
  dropped, and steps 4 and 5 use the classical method (DEC-065).
- The rented machines would cost more than €15 before VAT.
- A locked file would have to change.
- The declared attempts are used up.
- The final partition was read before the final evaluation.

## Next step

Gate 6 checks the shape of networks 1 to 3. Meanwhile, the pricers for a whole stock move into the
repository, and their speed is measured again with the trained networks.
