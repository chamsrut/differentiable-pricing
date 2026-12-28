# American Neural Pricer: Architecture Freeze v2.4

**Status:** Normative. Adopted by [decision-log.md](decision-log.md) DEC-050,
which supersedes [v2.3](american-neural-architecture-freeze-v2.3.md). Once this
document reaches `main` it is immutable: a substantive change needs v2.5 and its
own decision entry.

**What it governs:** the accuracy and speed targets, the baselines, the
synthetic data, the network, its C++ inference, cash dividends, the test on real
quotes, and the volatility surface.

**What it does not claim:** no network in this repository meets these targets
today. Every number in section 1 is an exploratory measurement from throwaway
code, not a project result.

v2.3 stays in the repository as history. Nothing in it is in force unless it is
restated here. Section 19 maps every v2.3 section to its place in this document.

## 1. Why v2.3 is replaced

v2.3 planned to study the existing network (E2c, 199,041 weights) further and to
port it to C++. Comparing methods **at equal accuracy** shows that this cannot
produce a useful result:

| Method | Error (RMSE) | Time per price |
|---|---:|---:|
| Network E2c, if ported to C++ | 1.2e-3 | 15–70 µs |
| 16-step tree, vectorized | 6.2e-4 | 0.7 µs |
| 1,024-step tree, this repository's engine | 1.0e-5 | 2,900 µs |
| 1,024-step tree, vectorized | 1.0e-5 | 270–320 µs |
| Smoothed tree with extrapolation, 32 and 64 steps | 3.6e-5 | 11 µs |
| Smoothed tree with extrapolation, 64 and 128 steps | 1.4e-5 | 20 µs |
| Andersen–Lake–Offengenden (ALO), fast setting | 1.9e-6 | 27 µs |

How to read it:

- One thread on a cloud VM. The plain tree is the average of the $N$- and
  $N+1$-step prices. The smoothed tree uses Black–Scholes prices at its last step.
- Errors other than E2c's are over 1,000 contracts drawn from the strata of
  `configs/american_option_dataset_v1.toml`, against high-precision ALO prices.
  On 125 of them, a smoothed tree with 8,192 and 16,384 steps agreed with that
  reference to 2.7e-8 (RMSE).
- E2c's error is on its own validation rows, against tree labels, after a short
  training on 32,768 rows. It does not show what a network of that size could
  reach. Its time is that of a plain network of almost the same size with random
  weights, without input preparation. The range covers single and double
  precision, one price at a time and batches of 256.
- ALO was timed through Python. Its authors report close to 100,000 prices per
  second per CPU at finite-difference accuracy, about 10 µs each
  ([abstract](https://ideas.repec.org/a/rsk/journ0/2464632.html)), so a native
  version should be faster than 27 µs.

Four conclusions follow:

1. E2c is less accurate **and** slower than a 16-step tree. Porting it or
   studying its Greeks would not change that.
2. At 1,024 steps this repository's tree is about 10 times slower than a
   vectorized one with identical prices, and smoothing gains another large
   factor. Beating the slow version proves nothing.
3. With a continuous dividend yield, the best classical methods need roughly
   10 µs at the target error. A 3 µs network would be a few times faster, not
   hundreds of times. The large gain is expected with cash dividends
   (section 13).
4. The error of a plain 1,024-step tree equals the accuracy the network is aiming
   for, so that tree cannot provide its labels or judge it.

## 2. The claim to be tested

> A small network, served in C++, prices American options within a stated error
> of a trusted numerical method, faster than every classical method at the same
> error. It still does so with cash dividends, on real SPY contracts, and inside
> a full implied-volatility inversion.

"The same error" is the important part. A speed figure is never reported without
the error it was measured at.

## 3. Targets

The normalized price error is

$$
e=\frac{V_{\mathrm{NN}}-V_{\mathrm{ref}}}{S\,e^{-qT}}.
$$

With cash dividends there is no yield $q$, so the divisor is the spot $S$.

| Quantity | Target | Status |
|---|---|---|
| RMSE of $e$ on the final set | at most 3e-5; aim for 1e-5 | Agreed |
| Time for one price, one core, all per-request work | at most 3 µs | Agreed |
| 99th percentile and maximum of $e$ | none yet | Open, section 20 |

"Agreed" means agreed with the project owner. The time target is for the price
alone. The time for price, delta, and vega together is always shown beside it.

On SPY at \$750, an error of 3e-5 is about 2 cents and 1e-5 is under 1 cent. The
most liquid SPY options can be quoted a cent or two wide, so step 4 will probably
need 1e-5 or better there. For a three-month at-the-money option, 3e-5 of spot is
about 0.015 volatility points. For short-dated or far-from-the-money options, the
same price error is many times larger in volatility.

"Equal error" means equal RMSE. The 99th percentile and maximum are always shown
beside it.

Targets come from what the price is used for. They are never moved because a
network does better or worse than expected.

Reports give the mean absolute error, RMSE, 95th and 99th percentiles, maximum,
and signed bias. They give them overall and by option type, maturity, moneyness,
volatility, and exercise region.

## 4. The five steps

The order is fixed. Each step has its own task specification, which fixes its
remaining thresholds before its first run.

| Step | Work | Done when |
|---|---|---|
| 1 | Fair C++ baselines and a reproducible data generator | The error-against-time table exists for every baseline, and the label method meets section 6 |
| 2 | A small network running in C++, continuous dividend yield | Go or no-go, below |
| 3 | Cash dividends | The step 2 comparison is repeated on contracts with cash dividends |
| 4 | Real SPY and XSP quotes | The tests in section 14 are reported, whatever they show |
| 5 | Volatility surface | The surface and the timing comparison in section 15 are reported |

**Step 2 is a go** if the network meets section 3 on the untouched final set,
has no material shape violation (section 12), and is faster than every baseline
in section 5 at equal or lower error. The interpolation table is the one
exception, below.

**Step 2 is a no-go** if the declared training attempts run out first. If the
network misses the targets on validation or on the second development holdout, the
final set is not opened. Record the result as it is and decide with the project
owner what to do before step 3.

**The interpolation table is a special case.** With a continuous yield the
problem has only four inputs, and a lookup table may win there. If it does, say
so. That does not stop step 3, because a table's size multiplies with every added
input, but the four-input case then is not the headline.

These steps carry out phases 1 and 2 of the locked stage-2 roadmap (DEC-028)
without changing their order. They do not test hypothesis H2 (transfer from the
European network), which stays open.

## 5. Fair baselines

Baselines:

- the project's own tree and PDE engines, unchanged, because matching them is
  part of the goal;
- a vectorized tree with identical prices;
- a smoothed tree with extrapolation;
- ALO, compiled natively;
- a PDE solver that handles early exercise with a direct solve instead of an
  iterative one;
- analytic approximations, including the one the network corrects;
- an interpolation table over the same inputs as the network.

The least-squares Monte Carlo engine stays a cross-check. It is not a speed
baseline.

Rules:

- Run each method at several settings, tuned for each error level, and plot error
  against time. Compare at equal error, never at one convenient setting.
- Time every method on the same machine, in the same process, pinned to one core,
  on the same contracts, and in the same number format unless stated. Treat
  denormal numbers the same way for all of them. Record the CPU model, compiler,
  flags, and commit.
- If the network is timed on a batch, the baselines may use the whole batch too,
  including several contracts per vector instruction.
- Time two workloads: random contracts, and a chain of strikes that share one
  maturity and volatility, where ALO can reuse its exercise boundary.
- Time all per-request work, including input preparation and output conversion.
- Report set-up cost separately: labels, training, and loading for the network,
  construction for the table.
- The final evaluation prices the same final contracts with the network, the
  label method, the reference, and every baseline, and reports all errors on those
  rows.

## 6. Labels and references

- **The label limit is an RMSE of 1e-6**, a tenth of the 1e-5 goal. Label errors
  do not average out like random noise. The network can learn them.
- **The reference limit is an RMSE of 1e-7**, a tenth of the label limit. It is
  shown by refining the reference, and a method from another numerical family
  confirms it to that level. The contracts for this are chosen without looking at
  any network.
- Step 3 sets its own limits for cash dividends: labels at most a tenth of its
  target, and a reference at least three times more accurate than the labels.
- Step 1 chooses the label method by measured accuracy and cost, on contracts
  that belong to no partition. Candidates are ALO and a smoothed tree with
  extrapolation. Extrapolating the plain 512- and 1,024-step averages did not
  help: the RMSE was 1.3e-5.
- Labels and reference are never the same method at the same setting. If they
  share a method, the labels are also compared directly with the method from the
  other family.
- The PDE gives a further independent check. It is run on at least two grids, on
  a subset fixed in advance.
- No reference is chosen after seeing which one favours the network. The reference
  is never used for training, model choice, or thresholds.
- Delta and vega labels have their own limits and are checked against a second
  method.
- An $N$-step tree price cannot be recovered from an $N+1$-step tree. Where
  several tree prices are combined, store each of them.
- The final report shows three differences, so that label error is never charged
  to the network or hidden inside it:

$$
V_{\mathrm{NN}}-V_{\mathrm{label}},\qquad
V_{\mathrm{NN}}-V_{\mathrm{ref}},\qquad
V_{\mathrm{label}}-V_{\mathrm{ref}}.
$$

## 7. Dataset and partitions

- The dataset is regenerated from committed source, one committed configuration,
  and a seed. The old `american-option-v1` dataset is not used.
- **One run generates every partition**, and one manifest describes them: train,
  validation, two development holdouts, final, and a stress set chosen in advance
  for economic reasons.
- **The final file is written once and then left alone.** Its digest and row count
  are computed in memory while it is written. After that, no code opens, hashes,
  or checks it until the final evaluation, not even to resume an interrupted run.
  The generator reports nothing derived from its rows.
- The final set is sampled neutrally, with strata weights fixed before
  generation. It never over-samples places where a network was seen to behave
  badly. Scans aimed at a network's weak spots are reported separately.
- "Out of sample" means an unseen contract. Changing the tree depth tests the
  reference, not generalization.
- The manifest records the generator version, source and configuration digests,
  compiler and flags, seed, ranges, strata, row counts, label method, and a
  digest for each file.
- The generator is built for a fixed instruction set in a pinned environment, so
  that the same configuration gives identical files on different cloud machines.
  Benchmark builds may use every instruction the CPU has.
- A small fixture is regenerated in CI and compared byte for byte. It has its own
  seed and no final set.

## 8. Development controls

- Every training attempt is recorded in an append-only file in Git with its
  configuration, seed, commit, training rows, and result. An attempt that crashes
  or cannot be scored still counts and is still recorded.
- The number of attempts is fixed before the first one.
- Model choice uses validation only. Every use of the first development holdout
  is logged. The second is opened once, as the last check before the final set.
- No agent and no development code opens a final set, and the data loader enforces
  this by refusing it. The final evaluation is one named command that a human
  types, once. Nothing is tuned afterwards under the same claim.
- A model chosen after many attempts is described that way.

## 9. Network

- **Small.** Plan for about 10,000 weights or fewer. The time target is the real
  limit.
- **Few inputs.** With a continuous yield, the price divided by the strike
  depends only on $S/K$, $rT$, $qT$, and $\sigma\sqrt{T}$. That is four inputs.
  Put–call symmetry, $C(S,K,T,r,q,\sigma)=P(K,S,T,q,r,\sigma)$, lets one network
  price both types. The symmetry does not hold with cash dividends, so step 3
  treats calls and puts separately.
- **A correction, not a full price.** The network adds a correction to a cheap
  approximation, so it does not have to learn what a formula already knows.
- **Trained on prices and sensitivities.** Delta and vega labels are used with
  the price labels.
- **Smooth.** The activation is smooth, so that sensitivities exist everywhere.

The exact output form, layer sizes, and loss weights are fixed in the step 2
specification.

## 10. Model file and C++ inference

- The model file is a manifest, raw weights, and test vectors. It is never a
  Python pickle.
- The manifest records input order, scaling, architecture, activation, number
  format, output form, weight digest, dataset and attempt identity, the selected
  training step, the training source and commit, and known limits.
- The C++ loader rejects anything that does not match the manifest. C++ output
  must match Python on the test vectors within a tolerance fixed in advance.
- C++ returns price, delta, and vega. The inversion needs vega.
- No timed call goes through Python.

## 11. Benchmark report

- Report the median and 95th percentile for one price and for a batch of 256,
  after a warm-up, over repeated runs, with their spread.
- Report the price alone, and the price with delta and vega.
- State the number format. If the network runs in single precision, include the
  rounding error in its reported error.
- Report the break-even count defined below.
- Operation counts and memory arithmetic are plausibility checks, never speed
  results.

The break-even count is the number of prices after which the network has paid
for its own set-up:

$$
n^{*}=\frac{t_{\mathrm{labels}}+t_{\mathrm{training}}}
{t_{\mathrm{baseline}}-t_{\mathrm{network}}}.
$$

The two times below the line are per price. The baseline is the fastest one at
equal error, and the count exists only if the network is faster than it.

## 12. Shape and Greeks

Check these separately over the declared ranges, on dense grids as well as on the
data:

- price is non-negative, at least the exercise value, and at least the price of
  the same European option;
- a call is worth at most $S$ and a put at most $K\max(1,e^{-rT})$;
- price is monotone and convex in spot;
- **price never decreases as volatility rises**, and it increases wherever
  immediate exercise is not optimal. The inversion depends on this;
- sensitivities stay smooth where the output form switches between branches,
  checked by comparing the derivatives before and after that form is applied.

With cash dividends, spot convexity and the volatility rule are tested over the
declared ranges and not assumed. Convexity can fail for a put whose spot is
comparable to the dividend.

Finite-difference shape tests and pointwise derivative tests are different tests
and are reported separately.

For Greeks:

- Keep three things apart: the network's derivative, the derivative of a
  finite-step method, and the true American Greek. Agreement with the second does
  not prove the third.
- Claim accuracy against the true Greek only where the reference Greek has been
  shown to converge. Price, delta, gamma, and vega may need different reference
  settings.
- Report absolute errors, sign disagreements, and the reference's own
  uncertainty. Use relative errors only where the reference is clearly different
  from zero, and say how many rows that leaves out.
- Any rule based on vega states its units. A near-zero vega means
  $|\partial V/\partial\sigma|/(S\,e^{-qT})\le 10^{-8}$. Report separately the
  cases where network and reference are both zero, where only the network is zero,
  and where the reference is too noisy to tell.
- Gamma is judged on accuracy, sign, and convexity. There is no near-zero test
  for gamma, because nothing here divides by it.

## 13. Step 3: cash dividends

- The model is the one in
  [pde-numerical-contract.md](pde-numerical-contract.md): the spot falls by the
  cash amount on the ex-date, and the holder may exercise just before.
- **A reference comes first.** ALO does not directly apply here. For puts, the step
  starts by building a solver for the integral equations of the exercise boundary,
  with one part for each period between two ex-dates. The PDE, another family,
  confirms it. For calls, the reference is the PDE on finer grids.
- **Labels of puts** come from the integral equations, because the training needs the
  boundary and the reaction of the price to it (DEC-063). **Labels of calls** come
  from the direct-solve PDE. The accepted label policy (`grid_1600x800`, DEC-025)
  covers the existing solver only, so both need their own accuracy check. Agreement
  with that grid is not enough: in the exploratory runs it differed from a much finer
  grid by up to 4.9e-6 of spot.
- At the ex-date the solver uses the limited monotone interpolation that the
  contract requires, because a plain cubic can overshoot near the strike.
- Dataset-scale labels need deterministic generation that can resume. The generator
  of task 10C replaces task 9C-C2b2 (DEC-029).
- The network reads the dividends one after another, from expiry back to today, so
  that any number of them fits. Task 10C lists its inputs, which include the borrow
  cost.
- This is expected to be the strongest case. A table grows with every input, and
  a good PDE solve costs around a millisecond.

## 14. Step 4: real quotes

The data is the private archive described in
[data-holdings-catalogue.md](data-holdings-catalogue.md): SPY options (American),
XSP options (European), futures, SPY quotes, and rates for 17 June, 18 June, and
30 July 2026.

Matching one price proves nothing, because some volatility always matches it.
The tests are:

1. **Approximation check.** On the quoted contracts, the network's error against
   the PDE is small compared with half the bid–ask spread. This does not validate
   the model against the market.
2. **Held-out quotes.** Quotes left out of a simple fit for one expiry are priced
   inside their bid–ask spread.
3. **SPY against XSP.** Their volatilities agree once forwards and dividends are
   aligned.
4. **The ex-dividend date.** SPY went ex-dividend on 18 June. The price changes
   from 17 to 18 June fit a pricer with the dividend better than one without it.
   17 June was also a Federal Reserve decision day, so the raw price move alone
   shows nothing.

Rules:

- **Run tests 2 to 4 with wrong pricers as well:** one without early exercise and
  one without the dividend. A test that a wrong pricer also passes tells us
  nothing, and the report says so.
- Fix every tolerance before looking at a result. The archive has been examined
  before (tasks 9A and 9B), so the tests are not blind. Say so in the report.
- The archive contains no dividend amounts and no borrow cost. Take the dividend
  from a public source and record that source. Estimate the borrow cost from
  quotes that no test uses, and never adjust it to make a test pass.
- Quotes outside the trained ranges are counted and reported, never dropped
  silently.
- Market data is never used to train the network.
- The archive and everything derived from it stay out of Git. Publishing any
  chart or statistic from it needs a recorded decision that the data licence
  allows it.

## 15. Step 5: volatility surface

- Invert each quote with the network's price and vega, using Newton steps inside
  a bracket.
- Convert the volatilities to European prices under the same forward, dividend,
  and borrow assumptions. Fit the surface so that **those** prices are free of
  butterfly and calendar arbitrage. The usual conditions do not apply to American
  prices.
- Run the same inversion with the network, with the fast PDE, and with any other
  baseline that applies. For XSP the baseline is the European formula.
- Report total time per surface, failed inversions, and the volatility error
  against the same inversion done with the reference pricer. A quote at its
  exercise value has no unique volatility, so count it separately.
- The network replaces only the pricing step. Root finding and surface fitting
  are still needed, and their time is part of the total.

## 16. Weight-space programming

Editing trained weights directly is a side experiment, not the main tuning
method. It starts once step 2 has a trained network. Candidates are enforcing a
symmetry, solving the last layer exactly, and shrinking the network.

Compare every edit with ordinary fine-tuning given the same data and compute.
Score both on fresh contracts, never on the final set, and record each edit as an
attempt.

## 17. What may be said about complexity

> Standard CRR backward induction has $O(N^2)$ time per option. A frozen neural
> network with $P$ parameters has fixed $O(P)$ inference work, which is $O(1)$
> with respect to CRR lattice depth $N$.

The network is never described as constant in its own size. Two more facts must be
stated with the claim:

- The plain tree's error falls roughly as $1/N$ (the proven bound for the American
  put is $O((\ln N)^{\alpha}/N)$, [Lamberton](https://arxiv.org/abs/1802.05614)),
  so halving it costs about four times the time. A trained network's error is
  fixed. It cannot be lowered by spending more time per price.
- Other classical methods converge much faster than the plain tree. No general
  claim of a better order is made.

The argument for the network is therefore the error-against-time chart and the
break-even count, not an asymptotic order alone.

## 18. Where work runs and what is saved

- GitHub Codespaces is the main place for development and long runs. The
  repository's `.devcontainer/` sets it up.
- Long runs follow [AGENTS.md](../AGENTS.md), "Long numerical runs".
- Push after every meaningful result, because a cloud machine is temporary.
- **Committed:** code, configurations, manifests, the attempt record, small
  reports on synthetic data, and the exported network file if it is under 1 MB.
- **Never committed:** datasets, training checkpoints, raw reports, and anything
  derived from the market archive. Datasets are rebuilt from the configuration
  and seed.
- The market archive reaches a codespace only when the project owner puts it
  there, for step 4.

## 19. What happened to each part of v2.3

| v2.3 | In v2.4 |
|---|---|
| §0A, §0 review notes | History |
| §1 scientific question | Replaced by section 2 |
| §2 terms | Kept in sections 6 and 7 |
| §3 tree depths are separate computations | Kept in section 6 |
| §4 reproducible tree labels | Changed: the label method is chosen by accuracy. The manifest rule is kept in section 7 |
| §5 partitions from one run, neutral final set | Kept in section 7 |
| §6 units of vega-based rules | Kept in section 12 |
| §7 development controls | Kept in section 8 |
| §8 three-way difference | Kept in section 6 |
| §9 price reference and its 5.5e-5 budget | Changed: the reference limit is 1e-7. Independence from network error is kept in section 6 |
| §10 independent PDE evidence | Kept in section 6 |
| §11 train on the base label, never on the final reference | Kept in section 6 |
| §12 deterministic model file | Kept in section 10 |
| §13.1, §13.3, §13.4 native inference | Kept in sections 10 and 11 |
| §13.2 C++ port of E2c | Dropped |
| §14 benchmark | Kept and widened in sections 5 and 11 |
| §15–§18 Greeks, vega units, branch switches | Kept in section 12 |
| §19 structural checks | Kept in section 12 |
| §20 metrics | Kept in sections 3 and 12 |
| §21 complexity wording | Kept word for word in section 17 |
| §22 the network replaces only the pricing step | Kept in section 15 |
| §23 phases, including the E2c Greek diagnostics | Replaced by section 4 |
| §24 open questions | Replaced by section 20 |
| §25 principles | Replaced by section 21 |

## 20. Open values

Each value is proposed in the named specification and approved by the project
owner before the first run that depends on it.

| Value | Fixed in |
|---|---|
| Label method and final reference method | Step 1 |
| Limits for delta and vega labels | Step 1 |
| Row counts and strata of the new dataset | Step 1 |
| Limits on the 99th percentile and maximum error | Step 2, before training |
| Batch size and number format for the 3 µs target | Step 2, before training |
| Number of training attempts | Step 2, before training |
| What counts as a material shape violation | Step 2, before training |
| Delta and vega error limits for the network | Step 2, before training |
| Representation of several dividends and of borrow cost | Step 3 |
| Tolerances for the four market tests | Step 4, before looking at results |
| Volatility error limit for the surface | Step 5, before the comparison |

## 21. Principles

These hold unless a later version changes them:

- Compare speed only at equal error, and only against the best version of each
  baseline.
- Labels are at least ten times more accurate than the goal. The reference is more
  accurate again, by a factor fixed in advance, and is confirmed by another
  family.
- Data is reproducible from committed source, and one run creates every
  partition.
- The final set is neutral, opened once, by a human.
- Every attempt is recorded.
- The network runs in C++ from a deterministic file.
- Price never decreases as volatility rises. The inversion depends on it.
- Greek claims go no further than the reference Greek supports.
- Real quotes test the pricer. They never train it.
- A test that a wrong pricer passes is not evidence.
- A negative result is a valid result and is reported as it is.
