# Project state

The canonical, living handoff: what the project believes, what it has actually
shown, and the exact next task. If this file and a narrative document (README,
[agentic-workflow.md](agentic-workflow.md)) disagree, this file wins. It does
**not** win against code, versioned configuration, frozen evidence, or a
normative contract — it summarizes and links those rather than restating their
numbers. Full precedence: [documentation-map.md](documentation-map.md).

**Update rule.** Whoever starts, changes the scope of, or completes a milestone
updates this file in the same change and appends a
[decision-log.md](decision-log.md) entry. A stale "exact next task" here is a
defect in this file, not a fact about the project.

---

## Research thesis

Can a smooth neural surrogate reproduce a trusted derivative pricer's prices
**and** its useful risk sensitivities, across a declared domain, at materially
lower end-to-end latency, with an error profile suitable for a stated decision?

Hypotheses, stage reference standards, metrics, and acceptance methodology:
[research-contract.md](research-contract.md). Not restated here.

The American specialization the current work answers, from the locked stage-2
roadmap (DEC-028): can a neural surrogate price American options with useful
accuracy while delivering materially faster inference than the numerical method
that generated its labels — and does that speedup carry through to
implied-volatility inversion and surface construction?

---

## Current accepted architecture

**[american-neural-architecture-freeze-v2.4.md](american-neural-architecture-freeze-v2.4.md)
is the normative parent of the American neural-pricer roadmap** (DEC-050). It
is a contract, not narrative; where any other document disagrees with it about
the American neural design, it wins. This file does not duplicate it. It replaced
[v2.3](american-neural-architecture-freeze-v2.3.md), which is kept as history.

What it settles:

- **Speed counts only at equal error.** Every method is compared on an
  error-against-time chart, against the best version of each classical method and
  not against this repository's unoptimized tree.
- **Targets.** An RMSE of at most 3e-5 of spot, aiming for 1e-5, and at most 3 µs
  per price on one core with all per-request work included.
- **Labels are ten times more accurate than the target**, so 1,024-step tree
  labels are not used. The reference is ten times more accurate again and is
  confirmed by a method from another numerical family.
- **Five steps, in order:** fair C++ baselines and a data generator; a small
  network in C++ with a go/no-go; cash dividends; real SPY and XSP quotes; the
  volatility surface.
- **The data discipline of v2.3 is kept.** One run generates every partition. The
  final set is neutral and is opened once, by a human. Attempts are budgeted and
  recorded. The network file is deterministic and never a pickle.
- **E2c is not developed further.** Exploratory measurements put a 16-step tree
  ahead of it in both accuracy and speed.

---

## Current implementation and evidence

**Stage 1 — European: complete, replicated, terminal.** A precommitted protocol
ran once end to end on a fresh 250,000-row dataset and a new seed; all 11
validation and locked-final gates passed with zero material European-bound
violations. `interpolation_test` is permanently consumed and is never rerun.
Frozen:
[results/european_replication_results_v1.json](results/european_replication_results_v1.json),
[results/european_validation_results_v1.json](results/european_validation_results_v1.json).

**Stage 2 — American reference engines: three, numerically independent.** C++
Black–Scholes with analytic Greeks; CRR (scalar and parallel batch); LSM policy
fitting and valuation, frozen as a cross-check
([results/american_lsm_crosscheck_results_v1.json](results/american_lsm_crosscheck_results_v1.json));
and a Crank–Nicolson discrete-dividend PDE oracle with a valuation-time
price/delta/gamma surface.

**An accepted PDE label policy exists — and authorizes labeling only.** Task
9C-C3 selected `grid_1600x800` and a fresh top-level session approved it
(DEC-025). It covers price on 22/22 regular cases, delta on 18/22, vega on
22/22; gamma is evaluation-only. The frozen report records
`authorizes_dataset_generation = false` and `authorizes_training_input = false`.
Frozen:
[results/american_pde_label_policy_v2_results_v1.json](results/american_pde_label_policy_v2_results_v1.json).

**The local CRR dataset is conditionally admitted, mapping-only.** 250,000 rows
of synthetic continuous-dividend-yield American CRR labels, Git-ignored and
untracked. Admission covers learning the known continuous-yield CRR mapping and
nothing else (DEC-033, DEC-034, DEC-035);
[american-crr-dataset-admission.md](american-crr-dataset-admission.md). It is
**not** regenerable from committed source, because the generator is on the
unmerged branch `feat/american-dataset-v1`. The current roadmap does not use it
and has a new, committed generator instead (task 10A).

**Task 9G — the one American neural experiment that has run — failed.** Its
locked `run-to-validation` was invoked once by the human operator. Every entry
gate passed, including an independent PDE mapping check at 21/21 rows and the
exact European-to-American transfer lift at all eight pinned probes. Neither
arm then passed every validation gate. Recorded outcome:
`status=validation_gates_failed`, `outcome=failure_to_learn`. Frozen:
[results/american_neural_pilot_results_v1.json](results/american_neural_pilot_results_v1.json)
(DEC-038); merged to `main` at `5c0ef6a` (PR #27).

**Task 9H — archived exploratory line, not merged, not a result.** The adaptive
price-model development loop that followed 9G reached a recorded price leader,
recorded E2c, and paused its attempt loop for a zero-training diagnostic phase
whose grids were predeclared and implemented but not scored. All of it — the
workbench, the append-only attempt ledger, the interim research brief, the
E2c checkpoint, and decision entries `DEC-041`–`DEC-048` — lives **only** on the
unmerged branch `experiment/task-9h-american-pricer-development`, archived at
tag `task-9h-v1-exploratory-pre-v2.3` (commit `3950ed0`). Its roadmap is
superseded (DEC-049, DEC-050); its evidence is preserved as exploratory history.

**Roadmap step 1 — complete (DEC-053, DEC-054).**
`cpp/fast/` holds a fast C++ version of every classical method, and one benchmark
compares them at equal error. On random contracts, at an RMSE of 1e-5 of spot, ALO
needs 1.2 µs per price and an interpolation table 0.34 µs. This repository's own tree
needs 3,012 µs for 1.04e-5. Close to the exercise boundary, ALO needs 3.0 µs and no
table is that accurate. A committed generator wrote 2,600,000 labelled contracts with a continuous
dividend yield, and their prices have an RMSE of 1.3e-7 at worst. A fresh top-level
session checked the labels with its own solver and accepted the method. Frozen:
[results/american_baselines_results_v1.json](results/american_baselines_results_v1.json),
[results/american_dataset_v2_manifest.json](results/american_dataset_v2_manifest.json),
[figures/american_baselines_error_time.svg](figures/american_baselines_error_time.svg).

**Roadmap step 2 — complete (DEC-060, DEC-062).**
[Task 10B](tasks/active/task-10b-network-inside-the-formula.md) puts a small network
inside ALO's formula: it corrects a first version of the exercise boundary, and the exact
formula does the rest. The pricer runs in C++ from a model file. The chosen network has 471
weights (DEC-059) and passed every gate. In the final evaluation, on 200,000 contracts that
nobody had opened before, its price RMSE is 3.7e-7 of spot, with a limit of 3e-6. A fresh
top-level session checked it with its own solver and accepted it, with conditions.

- **A lookup table is as good.** In the network's place, a table of 5.5 MB needs 150 ns per price
  and the network 160 ns, and the table has the lower RMSE. So with a continuous dividend yield, a
  network is not needed.
- **ALO needs 3.7 to 4.2 times as long** at the network's error, 2.1 times at 3e-6, and 1.6 times
  at 1e-5. When all options of a batch share one volatility, there is hardly a difference, and at
  1e-5 ALO is faster.
- **One condition is open.** Where the trained range ends, the pricer switches to ALO, and there the
  price can fall as volatility rises, by up to 1.8e-5 of spot. Step 3 has to fix this, before any
  price is inverted for its volatility (DEC-062).
- **The design of the chosen network was added during the task**, which departs from the approved
  plan (DEC-057).
- **The weight edits gained nothing** over ordinary training.

Frozen: [results/american_network_results_v1.json](results/american_network_results_v1.json),
[figures/american_network_error_time.svg](figures/american_network_error_time.svg).

**Not built:** no neural pricer for cash dividends, and no SPY dataset or surrogate.

---

## Current limitations and non-claims

- **Every neural-pricer result is synthetic.** No market data, quoted price, or
  calibration target enters any dataset, training run, or reported metric on
  the surrogate side. The separate read-only market track (tasks 9A/9B) does
  read real quotes, but produces no price, Greek, label, or calibrated value and
  feeds no dataset or training run; the two are never mixed.
- **One American neural surrogate is accepted, for a narrow case.** The network of task 10B
  prices options with a continuous dividend yield, inside its trained ranges (DEC-062). It knows
  no cash dividends, and it is not used to find implied volatilities before the condition above is
  met. Task 9G trained two arms and accepted neither. Its `failure_to_learn`
  is a valid, complete negative result and is never reinterpreted as a partial success —
  `transfer_validation_rmse_strictly_better = true` is a within-pilot
  observation confounded by the arm-seeded epoch shuffle, not evidence that
  transfer initialization helps (DEC-038).
- **One seed and one budget do not establish H2.** Any H2 claim needs a
  separately predeclared replication with at least five seeds and several label
  budgets (DEC-034).
- **Task 9G's `interpolation_test` is unconsumed and stays that way.**
  `final_evaluation_attempts = 0`, `final_partition_consumed = false`, and
  `final-evaluate` is **forbidden** under that protocol because its final-entry
  rule failed. Any future final evaluation needs a new predeclared protocol and
  a fresh final partition (DEC-038).
- **An accepted label policy is not an accepted dataset**, and neither is
  tracked demo code or its ignored local output. All three are separately
  gated (DEC-011, DEC-014, DEC-025).
- **The CRR dataset is not reproducible from committed source**, its label
  policy has **no frozen `docs/results/` evidence** on any branch, and its own
  contract section records that uncontaminated gates would have chosen
  `N = 4096` rather than `N = 1024` (DEC-031, DEC-033).
- **The CRR dataset carries a continuous dividend yield.** That is not a
  discrete cash-distribution schedule, so it cannot model SPY cash dividends,
  and it is never described as a no-dividend dataset (DEC-001).
- **Cross-engine agreement is thin.** Task 9G's independent PDE check passed
  21/21 rows as *mapping-consistency* evidence only — not a dataset-scale
  cross-check of 250,000 labels, not converged American-price truth, and not
  semantic-coverage evidence. The broader cross-check gate remains open
  (DEC-034, DEC-038).
- **Task 9E's near-duplicate gate cannot be satisfied retroactively** for this
  dataset version, because no threshold was predeclared before task 9D observed
  the distances. Those measurements stay descriptive (DEC-034).
- **Greek claims are bounded by reference quality.** Agreement with a
  finite-depth CRR Greek does not establish a continuous-American Greek unless
  the numerical Greek reference is itself adequately converged. Where it is not,
  the reference limitation is reported and no continuous-American claim is made
  (freeze v2.4, section 12). **There is no Gamma-degeneracy statistic**, and none is
  expected: the Vega metric exists because the declared downstream IV Newton
  workflow divides by Vega, and Gamma gets one only if a future declared
  workflow makes Gamma-near-zero operationally relevant. Gamma is assessed on
  accuracy, sign/convexity behaviour, and crossover curvature (freeze v2.4, section 12).
- **Speeds hold for the machines they were measured on.** The networks of task 10B and the
  classical pricers were timed together on a rented machine, and on the slower one of the cloud
  session (DEC-058). Another processor gives other times. Memory-bandwidth and FLOP arithmetic
  are plausibility checks, never latency results (freeze v2.4, section 11).
- **Interpolation only.** The network of task 10B was tested inside the ranges it was trained
  on, including contracts close to the exercise boundary. Outside them, its pricer switches to
  ALO. No scenario-shock partition has been built.
- **No calibrated curve or volatility surface exists.** The real-market track
  (tasks 9A/9B) reads three sessions of a proprietary quote archive read-only
  and produces no price, Greek, label, or calibrated value. In its processed
  partitions `exercise_style` and `contract_multiplier` are 100% null, so the
  XSP/SPY distinction phase 2 depends on is an external convention, not
  something the local bytes carry (DEC-031).
- **Offline snapshot checking has a known limit.** It detects internal
  inconsistency and tracked-input drift, but cannot authenticate a fully
  coordinated fabricated raw report plus snapshot (DEC-036, DEC-038).
- **`selection_pending_fresh_top_level_approval = true` in the frozen v2
  snapshot is historical and correct.** The report predates its approval; the
  snapshot is never edited to flip it (DEC-027).

Study-specific non-claims that remain in force — correlated harvested rows,
group-level partitioning, effective sample size, gamma's evaluation-only status,
the `stress_euro_short_low_vol_atm` descriptive failure, and the
`is_a_rigorous_bound = false` scale estimates — are stated in
[pde-numerical-contract.md](pde-numerical-contract.md) and the linked decision
entries (DEC-006, DEC-007, DEC-009, DEC-016, DEC-017, DEC-026), which remain
authoritative for them.

---

## Exact next task

**Step 3, cash dividends: check the shape and the speed of networks 1 to 3.**
[Task 10C](tasks/active/task-10c-cash-dividends.md) has the plan, and the project owner approved its
settings (DEC-063). `docs/american-dividend-attempts.jsonl` has the whole result of every gate.

- **The solver for the training prices** of puts is done (`cpp/fast/src/dividend_put.cpp`), and gate
  1 passed: on 4,000 prices, the PDE differs from it by an RMSE of 6e-9 of spot. The limit is 1e-7.
- **The pricer for a single put** is done, with all five Greeks (`cpp/fast/src/dividend_single.hpp`),
  and gate 2 passed: with the exact boundary in place of a network, its RMSE is 2.7e-7 of spot. The
  limit is 1e-6.
- **Calls, and the edges of the range,** are in the repository, too. Calls need no network: the
  pricer steps back from ex-date to ex-date (`cpp/fast/src/call_steps.cpp`). `dividend_option.cpp`
  in the same folder checks the range, and passes gradually to the PDE outside it.
- **The scripts for gates 4 and 6** are done, and so is the one for the errors outside the trained
  range (`scripts/measure_american_dividend_network.py`). They were tried with small test networks.
  What gate 6 means at the edges of the range is open. The project owner decides about that before
  it judges a trained network (DEC-075). With the proposed rule, the best small test network passed
  every check in full size.
- **The code for the training is done**: the generator of the dataset, two kinds of networks, their
  model file, the training with its record, the check for gate 3, a script for MLflow, and the
  scripts that rent the machine. Four preliminary reviews looked at it, and their findings are
  fixed.
- **Attempts 1 to 4 are trained** (DEC-074), and gate 3 passed for all four. The dataset is not in
  Git. `scripts/generate_american_dividend_dataset.py` rebuilds it, and
  `docs/american-dividend-dataset.json` has the digest of every file.
- **Gate 4 passed for networks 1 to 3** (DEC-076). On `validation`, they keep every limit for the
  price and all five Greeks, also next to the exercise boundary. Their price RMSEs are 9.3e-7,
  7.4e-7, and 5.9e-7 of spot, and the limit is 3e-6. Their largest errors are 2.9e-5 to 5.1e-5, and
  that limit is 1e-4. The control, a network without the formula, failed: its price RMSE is 7.3e-4.
  The plan has the
  [table](tasks/active/task-10c-cash-dividends.md#all-errors-on-validation).
- **Some parts of the plan changed before any training**: the networks of the first attempts, their
  training, one edge of the range, and which puts count for gamma. The project owner approved that
  (DEC-071).
- **The pricer and its training were corrected twice** just before the first rental. The first time
  (DEC-072), some prices of puts fell while the volatility rose. The training also had wrong
  reactions next to the boundary, and its steps got worse near the end because of rounding errors.
  The second time (DEC-073), errors of the network bent the price as a function of the spot on 1 of
  280 random lines. The pricer now treats these errors differently. With the better of two test
  networks, none of a million lines was bent by more than the limit, and with the weaker one, 3
  were, the worst by about twice the limit. A single price takes one and a half times as long.
- **The project owner approved what this changes** (DEC-074): the better steps of the training
  (DEC-072), training on the finished prices, and a rental before the speed for a whole stock is
  measured again (DEC-073).
- **The main risk is the speed for a whole stock.** It decides whether the network stays. The risk
  before was the accuracy next to the boundary, where delta and vega missed their limits in tests
  with a twentieth of the data. Now they are at 35% or less of them.

**The first speed comparison missed one limit.** For single prices, the network's pricer was 2.7
times as fast as the best classical method, a new one that was written for this comparison. The
limit is 3 times. Since DEC-073, it is probably 1.7 to 1.8 times. The plan has the
[numbers](tasks/active/task-10c-cash-dividends.md#first-speed-comparison). The project owner decided
to go on (DEC-065): this limit counts as missed, and the speed for a whole stock decides instead.
There the network's pricer may take at most 80% of the time of every other method, with all
preparation.

**For a whole stock, the untrained network keeps that limit.** For 4,980 options on one stock, its
pricer needs 58% to 67% of the time of the fastest classical method for the prices, and 68% to 76%
with all Greeks. That is 0.2 to 0.3 ms and 0.5 to 0.7 ms on one core. The plan has the
[numbers](tasks/active/task-10c-cash-dividends.md#whole-stock). So the network stays. This was
before DEC-073 and has to be measured again. In tests, a whole stock hardly needed the new rule for
waiting, and without it, the time stays about the same. With it, all Greeks would take about 80%,
which is the limit. What the network does to the accuracy is only known after the training. The
pricers for a whole stock and the classical method are still prototypes outside the repository.

**Next**, the project owner decides two questions: what gate 6 means at the edges of the range
(DEC-075), and whether the 0.1% of options with the largest errors of rho count toward its limit
(DEC-076). The first has to be settled before gate 6 judges networks 1 to 3, and the second before a
holdout is opened. Meanwhile, the pricers for a whole stock move into the repository and are timed
again, with the trained networks. The plan also settles the condition of DEC-062: how the pricer
passes from the network to another method without a jump, and how a test looks at both sides of every
switch.

**If the dataset is gone.** It is not in Git, and a cloud machine is temporary. The
completion report of task 10A has the command that rebuilds it in about four minutes
and compares every file with the frozen manifest.

**Rented machines.** Step 3 uses the CPU machine of step 2's speed test, at
[Verda](https://verda.com/pricing). `scripts/verda_training.py` rents it for training, and
`scripts/verda_speed_test.py` for a speed test. They watch it, copy its results, and delete it. The
project owner starts these scripts on their own computer and approves every rental. A spot machine
can be stopped at any time, so the training saves its state after every step, and the script copies
the state from the machine about every minute. The next machine goes on from there. All 360 virtual
cores together priced about 150 times as many contracts per second as one core.

Three tests would show whether the work is good enough for a paper, or useful to a trading
desk. They are aims, not limits. The specification of each step sets its own limits.

1. With cash dividends, the network is faster than the best other methods at the same error.
   The small table above is one of them (step 3).
2. On real quotes, about 99% of the prices fall inside the bid–ask spread (step 4).
3. The implied volatilities of a chain of 5,426 options take about 0.03 s on one core
   (step 5). This is an estimate, for six prices per option at 1 µs each.

The last two come from a paper of 22 December 2026 that the results should be compared with:
[Neural De-Americanisation for Implied Volatility](https://arxiv.org/abs/2612.37692). Its
network, trained for 158 hours on a GPU, turns a whole American option chain, cash dividends
included, into implied volatilities. The authors report that over 99% of the contracts on 19 US
stocks reprice inside the quoted spread, and that a chain of 5,426 options takes 0.68 s on a
laptop processor. In that time, their network also estimates the borrow cost, which ours does
not.

**A trap.** Many source files, including the root `CMakeLists.txt`,
`pyproject.toml`, the pricing engines, and the Python bindings, are locked by
checksum, so new C++ goes in `cpp/fast/`.

Everything else under `tasks/active/` is completed, deferred, on hold, or
superseded. The lifecycle grouping is [tasks/README.md](tasks/README.md); specs are marked in
place and never relocated so that decision-log links keep resolving.

---

## Major completed milestones

| Milestone | Outcome | Evidence |
|---|---|---|
| European neural-pricer replication | Passed all 11 gates; terminal | [results/european_replication_results_v1.json](results/european_replication_results_v1.json) |
| American CRR reference (scalar + parallel batch) | Complete | [american-crr-contract.md](american-crr-contract.md) |
| American LSM cross-check | Complete, frozen | [results/american_lsm_crosscheck_results_v1.json](results/american_lsm_crosscheck_results_v1.json) |
| Tasks 9A/9B: market feasibility audit and state reconstruction | Complete, local-only, nothing staged | [market-state-reconstruction-contract.md](market-state-reconstruction-contract.md) |
| Task 9C-A: discrete-dividend PDE oracle | Complete | [pde-numerical-contract.md](pde-numerical-contract.md) |
| Task 9C-B: PDE label-policy pilot v1 | Frozen `no_policy_selected` — a valid negative result | [results/american_pde_label_policy_results_v1.json](results/american_pde_label_policy_results_v1.json) |
| Tasks 9C-C1/C2a/C2b1: valuation-time surface, grouped harvesting, three-surface vega | Complete, exploratory infrastructure; no frozen snapshot | [pde-numerical-contract.md](pde-numerical-contract.md) |
| Task 9C-C3: PDE label-policy v2 | Accepted `grid_1600x800`, externally approved; labeling only | [results/american_pde_label_policy_v2_results_v1.json](results/american_pde_label_policy_v2_results_v1.json) (DEC-025) |
| Task 9D: local data-holdings catalogue and integrity audit | Complete; admits nothing | [data-holdings-catalogue.md](data-holdings-catalogue.md) (DEC-031) |
| Task 9E: CRR dataset admission | Closed conditional and partial — mapping-only; cross-check, semantic-coverage, and near-duplicate gates not discharged | [american-crr-dataset-admission.md](american-crr-dataset-admission.md) (DEC-034, DEC-035) |
| Task 9G: American neural-pricer feasibility pilot | **Negative** — `validation_gates_failed` / `failure_to_learn`; final partition unconsumed | [results/american_neural_pilot_results_v1.json](results/american_neural_pilot_results_v1.json) (DEC-038) |
| Task 9H: adaptive American price-model development | Archived exploratory; roadmap superseded; not a project result | branch `experiment/task-9h-american-pricer-development`, tag `task-9h-v1-exploratory-pre-v2.3` (DEC-049) |
| Task 10A: fair C++ baselines and a reproducible data generator | Complete; label method accepted by a fresh top-level session | [results/american_baselines_results_v1.json](results/american_baselines_results_v1.json), [results/american_dataset_v2_manifest.json](results/american_dataset_v2_manifest.json) (DEC-053, DEC-054) |
| Task 10B: a small network inside ALO's formula | Complete; the network passed every gate, and a lookup table is as good; accepted with conditions by a fresh top-level session | [results/american_network_results_v1.json](results/american_network_results_v1.json) (DEC-060, DEC-062) |

---

## Operational constraints

- **An agent may launch a long numerical run once the user has approved it** or
  the task step that contains it. Hooks and CI never launch one, and a final
  evaluation is still typed by a human. Conditions:
  [../AGENTS.md](../AGENTS.md), "Long numerical runs" (DEC-051).
- **GitHub Codespaces is the main place for development and long runs**, set up
  by `.devcontainer/` (DEC-051). A codespace is temporary, so push after every
  meaningful result.
- **Frozen evidence is never hand-edited.** Each snapshot family has one
  designated generator/validator script;
  `scripts/freeze_pde_label_policy_v2_results.py --check`,
  `scripts/freeze_american_neural_pilot_results.py --check`,
  `scripts/freeze_american_baselines_results.py --check`, and
  `scripts/freeze_american_network_results.py --check` run offline in
  `scripts/check.sh` and CI, reading only tracked files.
- **Five contracts are content-digest-pinned** by task 9G's frozen protocol
  (`configs/american_neural_pilot_protocol_v1.toml`, enforced in
  `scripts/check.sh` and CI): [architecture.md](architecture.md),
  [research-contract.md](research-contract.md),
  [american-crr-contract.md](american-crr-contract.md),
  [american-crr-dataset-admission.md](american-crr-dataset-admission.md), and
  [pde-numerical-contract.md](pde-numerical-contract.md). Editing any of them by
  one byte fails that gate. They therefore still describe an earlier plan in
  places; where they disagree with the freeze about the American neural design,
  **the freeze wins**, and they are read as the record of what task 9G built.
  See [documentation-map.md](documentation-map.md), "Digest-pinned documents."
- **The proprietary market archive and everything derived from it stay out of
  Git**; CI never sees it (DEC-015).
- The full local gate needs `pip install -e '.[dev,train]'`; a missing
  pytest/PyTorch fails the gate rather than silently skipping the Python suite.
- **`clang-format` is not enforced in CI**, and locally it runs only when the
  tool happens to be installed. Never report `./scripts/check.sh` as having
  verified C++ formatting unless `clang-format` actually ran. Detail:
  [agent-system.md](agent-system.md), "Clang-format baseline problem."
- `.githooks/pre-commit` is inactive in a fresh clone until
  `scripts/install-git-hooks.sh` is run once.

## Known technical debt

- The clang-format/CI gap above — tracked, deferred to a future PR.
- `ladder_within_residual_scale` in the v2 runner is a dead reporting field
  whose condition can never fail. Deliberately **not** fixed: the runner is
  digest-pinned in a frozen snapshot's executable-source inventory, so editing
  it would break provenance reconciliation of terminal evidence (DEC-027).
- The v2 snapshot links its consumed remediation report only indirectly. A
  future schema version may store that digest directly — a forward-looking
  improvement, not a defect in the frozen result (DEC-027).
- `.claude/skills/` and any read-only triage subagent beyond `code-reviewer` /
  `numerical-reviewer` are planned, not implemented
  ([agent-system.md](agent-system.md)).

---

## Authoritative links

| Topic | Document |
|---|---|
| American neural-pricer architecture (normative parent) | [american-neural-architecture-freeze-v2.4.md](american-neural-architecture-freeze-v2.4.md) |
| Hypotheses, gates, data protocol, non-claims | [research-contract.md](research-contract.md) |
| Language boundary, artifact contract, stage-1 model math, phase-1 American representation | [architecture.md](architecture.md) |
| CRR lattice and convergence semantics | [american-crr-contract.md](american-crr-contract.md) |
| LSM estimand, uncertainty, control variate | [american-lsm-contract.md](american-lsm-contract.md) |
| PDE oracle, surface, harvesting, label policies v1/v2 | [pde-numerical-contract.md](pde-numerical-contract.md) |
| Market-state reconstruction and its input contract | [market-state-reconstruction-contract.md](market-state-reconstruction-contract.md) |
| CRR dataset conditional admission | [american-crr-dataset-admission.md](american-crr-dataset-admission.md) |
| Local data holdings (9D audit) | [data-holdings-catalogue.md](data-holdings-catalogue.md) |
| Decisions, append-only | [decision-log.md](decision-log.md) |
| Which document wins | [documentation-map.md](documentation-map.md) |
| Task index and lifecycle | [tasks/README.md](tasks/README.md) |
| Agent roles, review independence, planned pieces | [agent-system.md](agent-system.md), [agentic-workflow.md](agentic-workflow.md) |

## New-agent checklist

1. Read [../AGENTS.md](../AGENTS.md) in full.
2. Read this file in full.
3. Read
   [american-neural-architecture-freeze-v2.4.md](american-neural-architecture-freeze-v2.4.md)
   if the work touches the American neural-pricer roadmap.
4. Read the active task spec, [tasks/README.md](tasks/README.md) for lifecycle.
5. Read the normative contract for whatever you are about to touch.
6. Check `git status` and the current branch before doing anything else.
7. Launch a long numerical run only if the user approved it or its task step, and
   follow [../AGENTS.md](../AGENTS.md), "Long numerical runs".
8. Do not commit or push without an explicit instruction in the current
   conversation.
9. If you are reviewing rather than implementing, your findings are
   **preliminary** — see [agent-system.md](agent-system.md).
