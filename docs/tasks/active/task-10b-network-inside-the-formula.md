# Task 10B: A small network inside ALO's formula

## Status

`Completed`. Every gate passed, and the project owner reviewed the results before they were
frozen (DEC-060). A fresh top-level session accepted them with conditions (DEC-062). The
[completion report](#completion-report) below contains its corrections. One condition is left for
step 3: the price must not fall where the pricer switches to ALO.

The project owner approved the design and the [open values](#open-values) before any network
was trained (DEC-055). Two things changed later. The chosen network uses a design that was added
during the task (DEC-057), and the speed test counts on another machine (DEC-058). No limit
changed.

This is step 2 of
[../../american-neural-architecture-freeze-v2.4.md](../../american-neural-architecture-freeze-v2.4.md)
(DEC-050).

## Objective

Answer one question about American options with a continuous dividend yield: **can a
small network, served in C++, price them faster than the best classical method at the
same error?** The method to beat is ALO.

- **Go:** a network passes every gate below, including the final set, which nobody has
  opened before.
- **No-go:** the declared attempts run out first, or the chosen network fails on the
  second holdout or on the final set.

Both are valid results, and both are reported.

## Motivation

In step 1, ALO needed 1.2 µs for an error of 1e-5 (DEC-053). That leaves a network
little room. But ALO takes longer when it has to be more accurate, while a network's time
is fixed. So the comparison moves to an error of about 1e-6.

A small network that learns the price directly is unlikely to be that accurate. It would
have to learn four inputs and the kink of the price at the exercise boundary. This task
gives the network a much smaller job instead, and attempt 4 tests whether that was
necessary.

## Authoritative inputs

- [../../american-neural-architecture-freeze-v2.4.md](../../american-neural-architecture-freeze-v2.4.md),
  sections 3 to 12, 16, and 17. It wins over this file.
- [task-10a-fair-baselines-and-generator.md](task-10a-fair-baselines-and-generator.md),
  its frozen results, and `configs/american_dataset_v2.toml`.
- DEC-053 and DEC-054 in [../../decision-log.md](../../decision-log.md).
- [../../../AGENTS.md](../../../AGENTS.md), "Long numerical runs".

## The design

ALO writes the price of an American put as the European price plus an integral. The only
unknown in that integral is the exercise boundary: the spot price below which it is best
to exercise, at every moment until expiry. ALO spends most of its time finding it. Here
the network helps to find it, and the exact formula does the rest.

1. **First guess.** The QD+ approximation, which ALO also starts from, gives the boundary
   at 16 moments between now and expiry.
2. **Network.** It corrects the guess. Its inputs are built from three numbers: $rT$,
   $qT$, and $\sigma\sqrt{T}$. It returns seven numbers, which describe a smooth
   correction over the life of the option. The correction is zero at expiry, where the
   boundary is known.
3. **Formula.** Fifteen of the moments go into the integral. The last one, now, decides
   whether to exercise at once.
4. **Known error.** At the boundary the option is worth exactly its exercise value, and
   the slope of its price is known too. So the pricer can measure its own error there.
   Close to the boundary it subtracts that error, less and less with the distance. Without
   this step the price would jump slightly where the pricer switches to exercise.

Calls are priced as puts with spot and strike, and rate and yield, swapped. Delta is the
exact slope of this price, including step 4. Vega comes from two more prices, with the
volatility multiplied by 1.01 and by 0.99.

Why a small network may be enough:

- The spot and the strike are not inputs. The formula handles them exactly, including the
  kink at the boundary.
- What is left to learn is a small, smooth correction that depends on three numbers.
- Seven numbers describe it well. Chosen to get the price right, they leave an error of
  about 1e-8.
- Strikes with the same maturity and volatility need the network only once.

Attempt 3 tries a faster version without the first guess. The network then returns the
boundary itself, with only its value at expiry built in. That saves more than 0.2 µs, but
it is much harder to learn.

### Exact form

This is the put after the swap, with $v=\sigma\sqrt{T}$, $a=rT/v$, $b=qT/v$, and
$m=\max(-b,0)$.

| Part | Form |
|---|---|
| Moments | A share $\sin^2\theta$ of the life has passed. The moments are the 15 Gauss–Legendre points of $\theta$ between 0 and $\pi/2$, and now ($\theta=0$). $u=\cos\theta$ is 1 now and 0 at expiry |
| Boundary | $K e^{-v g(u)}$ with $g(u)=g_0(u)+u\sum_{k=0}^{6}c_k T_k(2u-1)$. Here $g_0$ is the first guess, $c_k$ are the outputs of the network, and $T_k$ are Chebyshev polynomials |
| Inputs | $\ln(0.01+a+m)$, $\ln(0.01+a)$, $\ln(0.02+v)$, and $\mathrm{asinh}(x)$ with $x=(b-a)/((a+m+0.001)v)$ cut to between -200 and 30. Each is scaled to between -1 and 1 over the training data |
| Activation | $x/\sqrt{1+x^2}$, which is smooth and cheap |
| Known error | $(1-h)^2\left((1+2h)E_0+hE_1\right)$ for $h<1$, where $h$ is the distance from the boundary in quarters of a standard deviation, $E_0$ the error of the price at the boundary, and $E_1$ the error of its slope there, per quarter of a standard deviation |
| Attempt 3 | $g_0(u)=\frac{1}{2}\left(g_T+\sqrt{g_T^2+u^2}\right)$, where $g_T=\ln(\max(q/r,1))/v$, at most 30, is the value at expiry |
| Attempt 4 | The European price plus $K(1-e^{-rT})+S\max(e^{-qT}-1,0)$ times the output of a plain network. The factor is an upper bound for the value of early exercise. The inputs are $\ln(S/K)/v$, $\ln(0.01+a)$, $\mathrm{asinh}(10(a-b))$, and $\ln(0.02+v)$ |

### Exploratory measurements

These come from throwaway code and from random contracts with their own seeds. No
partition was read, and no network was trained. They are hints, not results.

One program timed all rows in turn, on one core of the CPU model used in step 1, one price
at a time. The errors cover 17,723 random contracts and 4,595 close to the exercise
boundary. All of them can be exercised early. Calls with a negative rate are left out,
because the small table does not cover them. The four numbers behind ALO are its nodes,
iterations, boundary points, and price points. The improved ALO runs its iterations in
single precision and subtracts its known error too.

| Pricer | RMSE | RMSE near the boundary | Time |
|---|---:|---:|---:|
| ALO as in step 1, 5/3/8/16 | 1.2e-6 | 3.3e-6 | 2.73 µs |
| Improved ALO, 5/2/8/15 | 1.5e-6 | 2.9e-6 | 1.02 µs |
| Improved ALO, 5/3/8/15 | 1.0e-6 | 1.4e-6 | 1.27 µs |
| Improved ALO, 7/5/8/15 | 1.9e-7 | 5.7e-7 | 1.83 µs |
| This design, with a 0.8 MB table instead of the network | 2.1e-7 | 6.9e-7 | 0.67 µs |
| This design, with a polynomial of 1,470 coefficients instead | 9.1e-7 | 3.1e-6 | 1.01 µs |
| This design, network with 2 layers of 32 | not trained | not trained | 0.63 µs |
| This design, network with 2 layers of 64 | not trained | not trained | 0.69 µs |
| Network without the first guess, 2 layers of 64 | not trained | not trained | 0.42 µs |

- **The design works.** With a table in the network's place, it is 2.7 times as fast as
  the improved ALO at the same error.
- **A small network can be accurate enough.** The polynomial has as many coefficients as
  the smallest network here has weights, and on these contracts it meets every accuracy
  limit below.
- **ALO can be more than twice as fast as in step 1.** This improved ALO is the one to
  beat. The frozen results of step 1 stay as they are.
- **The first guess matters.** Used alone, it gives an RMSE of 1.4e-4. A 9 MB table that
  had to supply the boundary without it was no better.

### What to expect

- **Beating ALO is likely:** by about two times at an error of 1e-6, by one and a half
  times at 3e-6, and by almost three times if the network gets as accurate as the table.
  It will not be ten times. At 3e-6, the larger network would just miss the speed limit
  below, so in practice it has to be more accurate than that.
- **Beating the table inside the same design is a long shot.** The smallest network is
  only about 5% faster than the table, so it would have to be just as accurate. Attempt 3
  would be clearly faster, but it is hard to learn. If the table wins, the report says so
  (roadmap, section 4). A table grows with every added input, so the best case for a
  network is cash dividends, in step 3.

## In scope

1. **The pricer in C++**, in `cpp/fast/`: the four steps above and a loader for the model
   file. It returns price, delta, and vega. Like the other code there, it also runs on
   machines without 512-bit vectors.
2. **Its rivals:** the improved ALO, and the same design with a table instead of the
   network. The other methods of step 1 are timed again in the same program.
3. **The training code** in Python, with a data loader that refuses the final set.
4. **The attempts** listed below, each recorded in Git.
5. **Weight edits** of the best trained network (roadmap, section 16).
6. **The model file** (roadmap, section 10): a manifest, raw weights, and test vectors.
7. **Shape checks** on a dense grid.
8. **The benchmark report and chart.** They include the memory each method needs, the
   break-even count, and the complexity statement of roadmap section 17 with the measured
   slopes.
9. **The program for the final evaluation.** The project owner runs it, once.
10. **Two label checks that the independent review found thin** (DEC-054), described
    [below](#label-checks).

## Out of scope

- Cash dividends (step 3), market data (step 4), and the inversion and volatility surface
  (step 5).
- Networks with more than about 10,000 weights.
- Any change to an existing engine, contract, dataset, or frozen result.

## Predeclared conventions

### Open values

The project owner approved all of these (DEC-055). Errors are divided by $S\,e^{-qT}$ as in
step 1, and delta by $e^{-qT}$.

| Largest error allowed | All contracts | Near the boundary |
|---|---:|---:|
| Price, RMSE | 3e-6, aim for 1e-6 | 1e-5, aim for 3e-6 |
| Price, 99th percentile | 1.5e-5 | 5e-5 |
| Price, single worst | 1e-4 | 1e-4 |
| Delta, RMSE | 1e-4 | 3e-4 |
| Vega, RMSE | 2e-4 | 5e-4 |

| Value | Setting |
|---|---|
| Time for one price, on one core | At most 1 µs, aim for 0.6 µs |
| Speed against ALO | At least 1.5 times as fast as the fastest ALO setting that is at least as accurate |
| Number format | First guess and network in single precision, formula in double. ALO may do the same |
| Batch | The limits hold for one price at a time. Batches of 256 are reported beside it |
| Number of attempts | 12: eight training runs and four weight edits |
| Time per attempt | At most 3 hours on four cores |
| Early stop | After attempts 1 and 2, if neither has a price RMSE of 1e-5 or better on `validation` |
| Material shape violation | More than 1e-6 of spot, defined [below](#material-shape-violations) |

**Near the boundary** means the first 20,000 contracts of the same partition that can be
exercised early. Each is moved to a random distance of 0 to 0.5 standard deviations from
the exercise boundary, on the side where the option is held. Contracts that would leave
the log-moneyness of the dataset are skipped. The new labels come from the label method.

Where the values come from:

- **The volatility surface of step 5 needs them.** For a one-week option with a volatility
  of 20% and a delta of 0.1, the roadmap's 3e-5 is 0.12 volatility points, and 3e-6 is
  0.01. On SPY at \$750, 3e-6 is 0.2 cents, and 1e-4 is 7.5 cents.
- **They were set before any network existed.** The report also says whether the network
  meets the roadmap's own, looser limits of 3e-5 and 3 µs.
- **The limits for delta and vega** leave some room above what the formula itself reaches
  with an accurate boundary: 4e-5 and 5e-5, and near the boundary 1.8e-4 and 2.5e-4.
- **The labels are at least ten times more accurate.** Inside the trained range, their
  worst RMSE against the reference was 9.4e-8 for the price, 5.3e-6 for delta, and 1.0e-5
  for vega.
- **The early stop is generous.** The polynomial above is more than ten times better, so a
  network that misses it points to a mistake.
- **The time limits** hold on one type of rented machine: `CPU-TURIN.360V.1440G` of the
  provider Verda. The approved plan named the CPU model of step 1. The project owner changed
  that before the official speed test, and the limits are the same (DEC-058).

### Material shape violations

The pricer returns the largest of its own value, the European price, and the exercise
value, so it cannot fall below the other two. The remaining rules of roadmap section 12
are checked along lines through random contracts, drawn from the strata of the training
data with a seed of their own:

- 10,000 lines in the spot, each with 401 points across the declared moneyness and 201
  more within 0.1 standard deviations of the boundary;
- 20,000 lines in the volatility, each with 101 points from 5% to 80%.

Every point is compared with the whole line, not only with its neighbours, so that a slow
drift cannot hide. A violation is the amount by which a price moves the wrong way with the
spot, lies above the straight line between two others, falls as volatility rises, or
exceeds its upper bound. **A violation of more than 1e-6 of spot is material, and none is
allowed.** The price must also rise with every step in volatility at which the label's
vega is above 0.001 at both ends.

The exploratory code ran almost the same scan with seven million points. With the table,
the polynomial, or ALO in the network's place, it found nothing above 4e-7 and no step
without a rise. Without step 4 of the design, it found jumps of up to 5e-5.

Tests of the derivatives, and of the slopes on both sides of the exercise boundary, are
reported separately.

### Attempts

An attempt is one training run, or one weight edit together with its comparison.

| No. | Design | Weights | Purpose |
|---|---|---:|---|
| 1 | First guess and network, 2 layers of 32 | 1,447 | The fastest version of the main design |
| 2 | First guess and network, 2 layers of 64 | 4,935 | More accuracy for a little more time |
| 3 | Network without the first guess, 2 layers of 64 | 4,935 | Can it learn the whole boundary? |
| 4 | Plain network, 3 layers of 64 | 8,705 | Control: learns the value of early exercise directly, with the spot as an input |
| 5, 6 | The best design so far, with two other seeds | | Was the result luck? |
| 7, 8 | Reserve | | The reason is recorded before the run |
| 9–12 | Weight edits | | Solve the last layer exactly, remove neurons, and two in reserve |

- **Record.** Each attempt gets an entry in an append-only file in Git when it starts and
  when it ends, with its configuration, seed, commit, training rows, and result. A crashed
  attempt still counts. If the machine is lost, the same attempt may start again with the
  same configuration and seed, and the record says so.
- **Choice.** Only `validation` decides. Among the networks that pass gates 3 to 5, the
  fastest wins. If two are within 10% in time, the more accurate one wins.
- **Holdouts.** `holdout_1` is for checks along the way, and every use is logged.
  `holdout_2` is opened once, for the chosen network, as the last check before the final
  set.
- **Weight edits.** Each is compared with ordinary fine-tuning that gets the same data and
  time. Both are scored on 100,000 fresh contracts with a seed of their own. An edited
  network may be chosen like any other.
- **Tests of the code** use at most 10,000 random contracts of their own and take minutes
  at most. They are not attempts, and no choice may rest on them.

### Training

The same for every attempt, in a configuration that is committed before the first one:

- **Data:** `train` only. Contracts that can never be exercised early are left out,
  because their price is the European one. Negative vega labels are set to zero (DEC-054).
- **Goal:** the mean of the squared errors in price, delta, and vega, each divided by its
  limit for all contracts, and measured after the whole pricer. Added to it, with equal
  weight, are the squares of $E_0$ and of the error in delta at the boundary, divided by
  the limits near the boundary. No label is needed for these two. Attempt 4 has no
  boundary, so it uses that of the label method here.
- **Method:** Adam first, then second-order steps (Levenberg–Marquardt), which are
  affordable only because the network is small. Double precision throughout.
- **Selection:** the training step with the lowest price RMSE on `validation`.

The network is not trained to copy the exact boundary. It only has to get the price right,
which is much easier.

### Errors

- All errors are those of the C++ pricer, so they include its rounding.
- On `validation` and the holdouts, they are measured against the labels. On the final set
  they are measured against the reference, and the three differences of roadmap section 6
  are reported.
- The errors cover all contracts. They are also reported for only those that can be
  exercised early, because the others cost the network no error at all.
- The report gives everything that roadmap section 3 lists: mean absolute error, RMSE,
  95th and 99th percentiles, maximum, and bias, overall and by type, maturity, moneyness,
  volatility, and exercise region.

### Fair timing

- All methods run in one program with the same compiler flags, in turn, pinned to one
  core, over at least five rounds after a warm-up. The report gives the median, the 95th
  percentile, and the spread between rounds.
- An ALO setting counts as at least as accurate if its price RMSE on the same list is no
  higher than the network's. When delta and vega are timed too, their RMSEs must be no
  higher either.
- ALO gets every improvement that the network's pricer has: the code of the first guess,
  single precision, and the known error. The benchmark searches ALO's four settings for
  the fastest one at each error.
- The table inside the same design uses cubic interpolation in three inputs. It has one
  grid for each sign of the yield, filled with the boundary of the label method. Four
  sizes are tried, from 30 × 15 × 12 to 80 × 40 × 32. It is as good as the network if it
  meets the same limits and needs at most 10% more time.
- Every method faster than 10 µs prices at least 100,000 different contracts in random
  order, so that a large table has to be read from slower memory.
- The compiled loops of the trees start at multiples of 64 bytes, which removes the
  variation seen in step 1.
- The report covers one price, batches of 256 random contracts, and chains of 256 strikes,
  each with and without delta and vega.

### Outside the trained range

- Every strike is allowed, because the strike is not an input of the network.
- The pricer uses the network if some stratum of the training data contains a contract
  with the same three inputs. Otherwise it uses ALO and says so. The report gives the
  share and the cost of these cases on the stress list.
- A put with a positive rate and a slightly negative yield is the mirror image of a call
  with a negative rate. The data contains those down to a rate of -2%, so the network
  sees such cases in training.
- Contracts with two exercise boundaries are refused, as in ALO.

### Label checks

Both run before the first attempt, next to the exercise boundary, on the lists of step 1.

| Check | Setting | Largest RMSE allowed |
|---|---|---|
| Price: tree against reference | All four lists, 262,144 steps, twice as many as before | 1e-7, as in step 1 |
| Vega: labels against grid | All 191 contracts of the stress list, instead of 48, with 12,800 and 25,600 points | 5e-5 against the finer grid, a tenth of the network's limit. The two grids differ by at most half of that |

## Acceptance gates

1. **Formula.** With the boundary of the label method in place of the network, the price
   has an RMSE of at most 3e-7 against the reference, and 1e-6 near the boundary. This is
   checked before any training.
2. **Model file.** On the test vectors, C++ and Python differ by at most 5e-7 in the
   price, 1e-5 in delta, and 1e-4 in vega. The loader refuses a file that was changed.
3. **Accuracy.** On `validation`, the network meets every error limit.
4. **Speed.** It needs at most 1 µs for a price. It is at least 1.5 times as fast as ALO,
   and faster than every other baseline of step 1 at equal or lower error, except the
   interpolation tables. This holds on random contracts and near the boundary, for the
   price alone and with delta and vega.
5. **Shape.** It has no material shape violation.
6. **Second holdout.** On `holdout_2`, opened once after gates 3 to 5 have passed, the
   chosen network meets every error limit.
7. **Final set.** It meets the error limits for all contracts, in one evaluation that the
   project owner starts. Errors near the boundary are reported.
8. **Code.** `./scripts/check.sh` and CI pass, and no locked file has changed.

If gate 1, 2, or 8 fails, fix the cause. If no attempt passes gates 3 to 5, or the chosen
network fails gate 6, the result is a no-go, and the final set stays closed. Never loosen
a gate after seeing a result.

If a table inside the same design is as good as the network, a go is still a go, but the
report says so first.

## Run protocol

The project owner approved these runs with the plan (DEC-055), so an agent may launch them:

| Run | Expected time |
|---|---|
| The two label checks | About 20 minutes on four cores |
| 12 attempts, one after another | 1 to 3 hours for a training run, and at most 36 hours for all 12, on four cores |
| The benchmark | About 15 minutes on one core, with nothing else running |

1. The order is: label checks; the C++ pricer with gates 1 and 2; attempts 1 and 2; the
   early stop; the other attempts; speed and shape of every network that meets the error
   limits; the choice; `holdout_2`; reviews; the final evaluation.
2. A training run saves its state under `artifacts/` every few minutes and continues from
   there when restarted.
3. If the dataset is gone, the command in the completion report of task 10A rebuilds it
   and compares it with the frozen manifest.

**The final evaluation** is one command,
`python3 scripts/evaluate_american_network.py --final`, which the project owner types in a
Codespaces terminal.

- It refuses to start unless gates 1 to 6 are recorded as passed for exactly this model
  file, or if it was started before.
- Before it opens the final set, it records its start in the file of attempts and pushes
  that to GitHub, so that a lost machine cannot hide a first run.
- It reads the final files once and compares them with the frozen manifest while reading.
- It prices every final contract with the network, the label method, the reference, and
  every baseline, in about half an hour on four cores. This repository's own PDE engine
  runs at 200 × 100 points, because its finest setting would take two hours. For the two
  original engines, only prices are compared.
- Speed is judged in gate 4, not here. Afterwards nothing is tuned under this claim.

## Artifact policy

- **Committed:** code, configurations, the record of attempts, the chosen model file if it
  is under 1 MB, and a compact report with its chart. A script freezes the report after
  the project owner has reviewed it.
- **Committed since attempt 3**, as the project owner approved later (DEC-056): the model
  files of all attempts, under 100 kB each. On another machine, these commands put them
  where the scripts expect them:

  ```bash
  mkdir -p artifacts/american-network-v1
  cp -r cpp/fast/models/american-network-v1-attempts/. artifacts/american-network-v1/
  ```

- **Never committed:** datasets, saved training states, and raw logs. They stay under the
  ignored `artifacts/` and `data/` trees.

## Review requirements

`code-reviewer` for the C++ and the training code, and `numerical-reviewer` for the
method, the gates, and the comparison. Both are preliminary. Accepting the result needs a
fresh top-level session, as described in [../../agent-system.md](../../agent-system.md).

## Stop conditions

- One of the two label checks fails.
- Gate 1 fails, and the cause cannot be found.
- The early stop after attempts 1 and 2 applies.
- A locked file would have to change.
- Any code other than the final evaluation would need to read the final set.

## Completion report

Every gate passed, so step 2 is a go. Errors are fractions of the discounted spot. Everything is
committed:

- [the summary of all results](../../results/american_network_results_v1.json) and
  [the chart](../../figures/american_network_error_time.svg), both frozen (DEC-060, DEC-061)
- [the record of all attempts](../../american-network-attempts.jsonl)
- [the speed comparison](../../american-network-speed.json) and
  [the same one on a slower machine](../../american-network-speed-elsewhere.json)
- [the report of the final evaluation](../../american-network-final-evaluation.json)

**The verdict.** Attempt 8 is the chosen network (DEC-059). It has 471 weights.

- **A lookup table is as good.** In the network's place, a table of 5.5 MB is slightly faster, and
  its RMSE is lower. Only its largest errors are worse: 4.0e-5 near the boundary, against 1.4e-5
  with the network. A table of 1.6 MB is faster still and also meets every limit, but it is less
  accurate. So with a continuous dividend yield, a network is not needed. As the roadmap says,
  this case is then not the headline.
- **ALO, the best classical method, needs 3.7 to 4.2 times as long** at the network's own error of
  3.7e-7. The fastest setting that is at least as accurate has an RMSE of 2.4e-7 and needs 4.2
  times as long. One with 3.95e-7 needs 3.7 times. At the largest error that the plan allows, 3e-6,
  ALO needs 2.1 times as long, and 1.6 times at 1e-5, the aim of the roadmap.
- **The price can fall slightly as volatility rises**, where the trained range ends and the pricer
  switches to ALO. This was found after the gates, see [the shape](#the-shape).

| Gate | Result for this network |
|---|---|
| 1. Formula | Passed. With exact boundaries, the formula has a price RMSE of 1.8e-7, and 6.5e-7 near the boundary |
| 2. Model file | Passed. C++ and Python differ by at most 6.4e-9 in the price |
| 3. Accuracy | Passed on `validation` |
| 4. Speed | Passed: 160 ns for one price, and ALO needs 4.2 times as long |
| 5. Shape | Passed as planned. In 8 million prices, no violation is above 7e-12, with a limit of 1e-6. A finer test finds violations at the edge of the trained range, see [the shape](#the-shape) |
| 6. Second holdout | Passed |
| 7. Final set | Passed |
| 8. Code | Passed at commit `0a89b81`, with `./scripts/check.sh` and CI. No locked file has changed |

**Accuracy.** `holdout_2` was opened once, for this network. The project owner started the final
evaluation once, on 28 December 2026 in a GitHub codespace, at commit `1a70a0e`. It read 200,000
contracts that nobody had opened before. No choice rests on either.

| All contracts / near the boundary | `validation` | `holdout_2` | Final set | Limit |
|---|---:|---:|---:|---:|
| Price, RMSE | 3.7e-7 / 1.02e-6 | 3.7e-7 / 1.02e-6 | 3.7e-7 / 1.05e-6 | 3e-6 / 1e-5 |
| Price, 99% are within | 1.6e-6 / 3.9e-6 | 1.6e-6 / 3.8e-6 | 1.6e-6 / 4.0e-6 | 1.5e-5 / 5e-5 |
| Price, largest | 1.1e-5 / 1.0e-5 | 9.3e-6 / 1.2e-5 | 1.25e-5 / 1.27e-5 | 1e-4 / 1e-4 |
| Delta, RMSE | 4.2e-5 / 1.6e-4 | 3.7e-5 / 1.6e-4 | 3.9e-5 / 1.6e-4 | 1e-4 / 3e-4 |
| Delta, largest | 0.0029 / 0.0034 | 0.0022 / 0.0040 | 0.0031 / 0.0030 | None |
| Vega, RMSE | 6.1e-5 / 2.6e-4 | 6.0e-5 / 2.4e-4 | 6.1e-5 / 2.3e-4 | 2e-4 / 5e-4 |
| Vega, largest | 0.0048 / 0.0056 | 0.0050 / 0.0043 | 0.0046 / 0.0038 | None |

- **On the final set, the limits near the boundary do not apply.** The plan only asks for a
  report. The network would meet them.
- **The largest errors come from samples, so they are not bounds.** The independent session searched
  inside the ranges for the worst contracts. It found errors of 4.9e-5 in the price, 0.012 in delta,
  and 0.0075 in vega.
- **Not everything here has a committed source.** The largest errors in delta and vega on
  `validation` and `holdout_2`, and the comparison with exact boundaries in the next point, come
  from reports under `artifacts/`.
- **Nearly all of the error in delta and vega comes from the formula** with its few points, not
  from the network: on `validation`, exact boundaries instead of the network gave the same RMSE.
  On the contracts of the speed test, ALO and the table have about the same largest errors as the
  network.
- **The other pricers on the final set.** All 58 settings ran. The RMSE is 2.3e-7 for the fastest
  ALO of the table below, and 2.7e-7 for the table of 5.5 MB. The project's tree comes closer with
  more steps: 1.5e-4 with 64 steps, 3.9e-5 with 256, and 9.8e-6 with 1,024.

#### The shape

**Where the trained range ends, the price can fall as volatility rises.** There the pricer switches
between the network and ALO, and the price jumps by the network's error. This never happens as the
spot moves, because the range does not depend on the spot.

| Lines from 5% to 80% volatility | Switches | Price falls by more than 1e-6 | Largest fall |
|---|---:|---:|---:|
| Independent session | 4,804 | 3.7% | 1.6e-5 |
| Repeated by the implementer, 25,000 lines | 4,805 | 4.0% | 1.8e-5 |

Of the falls in the second row, 88% are below 7% volatility, and the price is back after at most
0.05 volatility points. The independent session found up to 0.1. Gate 5 missed them, because its
points are 0.75 volatility points apart. Neither of these two tests is in the repository. Step 3
fixes the pricer and adds such a test (DEC-062).

**At the exercise boundary, nothing jumps.** The
[report of gate 5](../../american-network-shape.json) also has the slopes that the plan announced.
At 5,069 boundaries, the price differs from the exercise value by at most 6e-16. Delta differs from
that of exercising by at most 6e-8 at 99% of them, and by at most 1.8e-5 at all of them. No vega is
below -2e-11.

**The attempts.** Errors are the price RMSE on `validation`, with a limit of 3e-6. The models are in
`cpp/fast/models/american-network-v1-attempts/` (DEC-056).

| Attempt | Design | Weights | Error | Gates 3 and 5 |
|---|---|---:|---:|---|
| 1 | First guess, 2 × 32 neurons | 1,447 | 2.9e-7 | Passed |
| 2 | First guess, 2 × 64 | 4,935 | 3.1e-7 | Passed |
| 3 | No first guess, 2 × 64 | 4,935 | 7.5e-7 | Failed near the boundary |
| 4 | Plain network without the formula, 3 × 64 | 8,705 | 8.5e-6 | Failed every error limit |
| 7 | Shared curve (DEC-057), 2 × 32 | 1,447 | 3.1e-7 | Passed |
| 8 | Shared curve, 2 × 16 | 471 | 3.7e-7 | Passed |
| 5, 6 | Attempt 7 with other seeds | 1,447 | 3.5e-7, 3.1e-7 | Passed |
| 9 | Attempt 6 with an exact last layer | 1,447 | 3.1e-7 | Passed |
| 10 | Attempt 6 without half of its neurons | 471 | 3.8e-7 | Passed |

All eight networks that passed gates 3 and 5 also passed the speed test.

**Speed on the rented machine**, one core of an AMD EPYC 9655, one contract at a time, against
the fastest setting that is at least as accurate:

| | Network | ALO | ALO needs | Table in its place |
|---|---:|---:|---:|---:|
| Price, random contracts | 160 ns | 670 ns | 4.2 times as long | 150 ns |
| Price, near the boundary | 190 ns | 610 ns | 3.2 times | 170 ns |
| Price, delta, and vega, random | 420 ns | 1,960 ns | 4.7 times | 370 ns |
| Price, delta, and vega, near the boundary | 460 ns | 1,750 ns | 3.8 times | 410 ns |

- **The clock is coarse.** On this machine, the times of single prices come in steps of 10 ns.
  Batches have no such steps. In batches of 256 random contracts, the network needs 133 ns per
  price, ALO 583 ns, and the table 119 ns.
- **This affected the choice.** Attempt 9 has an error on `validation` that is 18% smaller. One
  price took 180 ns with it, and 160 ns with attempt 8, so it was more than 10% slower and lost.
  But in batches it needs only 7% more time, and on the machine of the cloud session 6%. With a
  finer clock, the rule would probably have chosen attempt 9. It was applied as written.
- **On a chain with one volatility, there is hardly a lead.** There, 256 options share one
  exercise boundary for the puts and one for the calls, so ALO finds only two. It then needs
  52 ns per price, and the network 48 ns. A less accurate setting of ALO, 4/1/4/7, needs only
  39 ns there and is faster than the network. Its RMSE on random contracts is 9.8e-6. On a real
  surface, every strike has its own volatility and its own boundary, like random contracts.
- **All 360 virtual cores together** manage 1.15 billion prices per second with the network,
  0.25 billion with ALO, and 1.20 billion with the table.
- **On the slower machine of the cloud session**, ALO needs 3.5 to 5.1 times as long as the
  network, and the table needs 7% to 9% less time than the network.
- **Outside the trained range**, ALO takes over, at the setting that made the training labels.
  That happened for 53 of 200 stress contracts, and took 11 µs per price, or 32 µs with delta and
  vega.
- **The roadmap's own limits** are looser: an RMSE of 3e-5 and 3 µs per price. The network meets
  both.

**The same comparison at fixed errors.** Microseconds per price, for random contracts priced one
at a time. A column is an RMSE of at most that size, and 3e-6 is the limit of the plan. A dash
means that no tested setting is that accurate. The slowest pricers only got the first contracts of
the list. The project's tree with 1,024 steps, for example, has its error from 675 contracts and
its time from 41. On the 200,000 contracts of the final set, its error is the same, 9.8e-6.

| Method | 1e-4 | 1e-5 | 3e-6 | 1e-6 | The network's error |
|---|---:|---:|---:|---:|---:|
| Network | 0.16 | 0.16 | 0.16 | 0.16 | 0.16 |
| Table in the network's place | 0.14 | 0.14 | 0.14 | 0.14 | 0.15 |
| Table of prices (step 1) | 0.13 | 0.15 | – | – | – |
| Improved ALO | 0.25 | 0.25 | 0.34 | 0.41 | 0.67 |
| ALO of step 1 | 0.37 | 0.40 | 0.93 | 1.27 | 1.70 |
| Smoothed tree with extrapolation | 1.22 | 4.73 | 28.2 | 79.7 | – |
| Vectorized tree | 5.63 | 39.8 | 334 | – | – |
| Direct-solve PDE | 15.4 | 53.2 | 194 | 729 | 729 |
| The project's tree | 76.7 | 1,200 | – | – | – |
| The project's PDE | 3,225 | – | – | – | – |

**Complexity.** Standard CRR backward induction has O(N²) time per option. A frozen neural
network with P parameters has fixed O(P) inference work, which is O(1) with respect to CRR
lattice depth N. Two facts belong to this claim. The error of the tree falls roughly as 1/N,
while the network's error is fixed: more time per price does not lower it. And other classical
methods converge much faster than the plain tree. So no better order is claimed in general.

The last column shows how many times as long a method takes for half the error. It is an average
over the tested settings, not an order for ever smaller errors. The two fast trees have fixed
costs that hide a part of N² at small N. Between their two finest settings, half the error takes
2.8 and 2.6 times as long.

| Method | Work per price | Half the error takes |
|---|---|---:|
| The project's tree, N steps | N(N+1)/2 node updates | 4.0 times as long |
| Vectorized tree, N steps | The same | 2.4 times |
| Smoothed tree with extrapolation, N steps | O(N²) node updates | 2.0 times |
| The project's PDE, N time steps and M spot prices | O(NM) grid updates in every iteration | 1.9 times |
| Direct-solve PDE, N time steps and M spot prices | O(NM) grid updates | 1.7 times |
| ALO of step 1: n boundary points, m iterations, l and p integration points | O(nml) normal probabilities for the boundary, and O(p) for the price | 1.3 times |
| Improved ALO | The same, but fewer are enough | 1.2 times |
| Network with P weights | O(P) multiplications for the boundary, and O(p) normal probabilities for the price: 32, or 64 close to the boundary | The error is fixed |

For the network's error, the project's tree would need about 27,000 steps and 0.8 s per price,
and the vectorized tree about 14 ms. Both are extrapolated from their finest settings. The
direct-solve PDE needs 0.73 ms, which is measured.

**What it costs before the first price.** The labels and the training of attempt 8 took 10 hours
of one core. Against ALO at the network's error, that pays off after about 72 billion prices. With
all ten attempts, it is 105 hours and about 740 billion prices. Against the table, it never pays
off: the table is filled in one second on the rented machine. The weights take 1.9 kB, and the
table 5.5 MB.

**The weight edits gained nothing.** Solving the last layer exactly lowered the error of attempt
6 by 0.4%, and ordinary training of the same length by 1.1%. After removing half of its neurons,
attempt 6 was as accurate as attempt 8, which had that size from the start. With as much extra
training, attempt 8 was 11% more accurate than the edited network.

**What remains open for step 3.** With one cash dividend, the boundary has two more inputs. A
table with 20 points for each would have about 2 GB, while a network would only get a few more
weights. This is where a network could be better than a table. It is an expectation, and step 3
has to test it.

**Label checks: both passed**, on commit `97136fc` with an Intel Xeon at 2.80 GHz. The
command was `python3 scripts/check_american_labels.py`.

| Check | RMSE | Largest allowed |
|---|---:|---:|
| Tree with 262,144 steps against the reference: 868 random contracts | 2.8e-8 | 1e-7 |
| The same: 200 contracts near the boundary | 3.5e-8 | 1e-7 |
| The same: a chain of 256 strikes | 1.6e-9 | 1e-7 |
| The same: 191 stress contracts | 5.5e-8 | 1e-7 |
| Vega at the boundary: labels against the grid with 25,600 points | 1.7e-6 | 5e-5 |
| Vega at the boundary: that grid against the one with 12,800 points | 8.6e-6 | 2.5e-5 |

**How to repeat the rest.** Every command adds its result to
[the record](../../american-network-attempts.jsonl), and limits and seeds come from
`configs/american_network_v1.toml`.

| Step | Command |
|---|---|
| Gate 1 | `python3 scripts/measure_american_network.py formula` |
| Attempts 1 to 4 | `python3 scripts/train_american_network.py ATTEMPT` |
| Attempts 5 to 8 | The same with `--form`, `--hidden`, and `--reason` |
| Attempts 9 to 12 | `python3 scripts/edit_american_network.py ATTEMPT KIND --parent P --reason "..."` |
| Gates 2 and 3 of an attempt | `python3 scripts/measure_american_network.py accuracy ATTEMPT` |
| Gate 5 of an attempt | `python3 scripts/measure_american_network.py shape ATTEMPT` |
| Gate 4 of all good attempts together, on a rented machine | `python3 scripts/verda_speed_test.py`, by the project owner |
| The same comparison elsewhere | `python3 scripts/benchmark_american_network.py` |
| A check on the first holdout | `python3 scripts/measure_american_network.py holdout_1 ATTEMPT` |
| The choice | `python3 scripts/measure_american_network.py choose` |
| Gate 6 | `python3 scripts/measure_american_network.py holdout_2` |
| A rehearsal of gate 7 on validation data | `python3 scripts/evaluate_american_network.py --rehearse` |
| Gate 7, by the project owner. It ran once and does not start again | `python3 scripts/evaluate_american_network.py --final` |
| A summary and a chart for a review | `python3 scripts/freeze_american_network_results.py --draft FOLDER` |
| The frozen copy, after that review | The same script with `--freeze`, then `--check` |

**Details that the plan left open.** They were settled before any of these results existed.

- **Weight edits.** Solving the last layer takes minutes. Its rival is the same network with
  as many minutes of ordinary training. Removing neurons gets half the time of a training
  run. Its rival gets the other half, and it is the network that had the smaller size from
  the start. So both have the same size and the same training time behind them. The rival
  keeps its first weights if more training does not help.
- **Speed.** The errors behind "equal error" are measured against the reference, on the
  contracts that are timed. The list near the boundary has 100,000 contracts, like the
  random one. The comparison stops without a result if other programs use more than 0.12
  cores at any time, which is 3% of four cores. On a machine with more than 120 cores, the
  limit is 0.1% of it.
- **The rented machine** (DEC-058). It starts once no attempt is running, and nothing is added
  to the record until its results are back, because the entries form a chain. The project owner
  starts `scripts/verda_speed_test.py` on their own computer. It asks before it rents a spot
  machine, copies the results, and deletes the machine. The machine itself runs
  `scripts/rented_speed_test.sh` and gets no secret. Anywhere else, the comparison is saved but
  does not count. It also runs on the machine of the cloud session, and that report is copied to
  `docs/american-network-speed-elsewhere.json`, so that the summary shows both. Labels and
  training were timed in the cloud session. So the break-even count of the rented machine is
  probably too high, which favours the rivals.
- **All cores at once.** At the end of the comparison, all cores price random contracts with
  the same method, and the methods take turns. This shows how many prices per second the whole
  machine manages. Every core has its own pricer, and all cores share each table. This is not
  a part of gate 4.
- **Delta and vega.** The report also names the fastest ALO whose price error alone is equal.
  Otherwise a slightly larger error in vega could hide a rival that is as good in practice.
  This is not a part of gate 4.
- **Final evaluation.** If it is stopped after the final set is opened, the same command
  on the same machine goes on. It reads the final files only once and computes nothing
  twice. A start that is recorded on any branch of GitHub stops a start elsewhere.
- **Choice.** "Within 10%" counts from the fastest network. The times are those of one
  price alone, on random contracts, from one run that times all networks together.

**One rival was added later**, when attempt 3 had shown that the whole boundary can be
learned. The comparison now also times tables that hold the whole boundary, in the same four
sizes. They are much better than the 9 MB table of the exploratory measurements, because
their first axis has more points where the rate and the yield are close. There the boundary
bends sharply. On 10,000 random contracts, 1.6 MB were enough for an RMSE of 1.1e-6. The new
rival can only make the comparison harder for the network.

**One design was added for the reserve attempts**, after attempt 3 had failed (DEC-057).
Attempt 1 spends about a third of its time on the first guess. Attempt 3 did without one and
just missed the limits. The form `corrects_shared_curve` has a cheaper first guess instead. In
the right units, the exercise boundaries of all puts are nearly one curve. A short formula
gives that curve, and one step like that of Halley's method finds the boundary on it.
[shared_curve.hpp](../../../cpp/fast/src/shared_curve.hpp) explains the formula. The network,
its inputs and outputs, ALO's formula, and the training stay the same.

- **What it rests on.** The formula has 18 constants. They were fitted once to the exact
  boundaries of 7,500 random contracts from the strata of the training data, drawn with a
  seed of their own. No partition was read, and no network was trained for it. The code of
  the fit was throwaway, so the constants cannot be fitted again in exactly the same way.
- **A departure from this plan.** No choice may rest on tests of the code, but here such tests
  decided what the reserve attempts are used for. The implementer decided this, not the
  project owner. The verdict does not depend on it: `validation` alone still decides between
  the networks, the new ones count as attempts like all others, and no limit has changed.
- **What to expect.** In rough timings beside other work, on another processor than that of
  step 1, a network with two layers of 32 needs 0.30 µs instead of 0.45 µs. Used alone, the
  new guess has an RMSE of 2.9e-4 on the random list of step 1, and the first guess 1.5e-4.
  So it is open whether the network gets as accurate as attempt 1.
- **Its rivals.** The improved ALO and the tables can start from the same curve, and the
  comparison times them with both starts. In rough timings, neither gained from it. Networks
  also add up their sums in pairs now, which makes them a little faster.
- **Gates.** The pricer has changed. So gates 1 to 5 are repeated for every network that meets
  the error limits, before one is chosen. The script refuses older results.
- **Order.** The reserve attempts run before attempts 5 and 6, because those repeat the best
  design so far.
