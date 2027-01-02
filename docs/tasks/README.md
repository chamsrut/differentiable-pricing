# Task index

Every task specification lives at a **stable path** under
`tasks/active/`, whatever its lifecycle state. This repository marks task
status **in place** and never relocates a spec: a completed or deferred spec
stays where it was written so that every link recorded in
[../decision-log.md](../decision-log.md) — an append-only file whose entries
are never edited — keeps resolving, and so that the two source files that name
a spec path directly keep working
(`python/tests/test_pde_label_policy_v2.py` and
`python/src/differentiable_pricing/american/pde_label_policy_v2.py`, the latter
digest-pinned inside a frozen snapshot's executable-source inventory).

This file is that lifecycle grouping. It is the index; the directory layout is
not. The authoritative status of any task is the `## Status` block inside its
own spec.

## Active

Exactly one forward-looking task is active.

| Task | Spec | State |
|---|---|---|
| 10C — cash dividends | [active/task-10c-cash-dividends.md](active/task-10c-cash-dividends.md) | `Active` — step 3 of the roadmap, with approved settings (DEC-063); gates 1 and 2 passed (DEC-067); the limit for single prices was missed (DEC-065); the one for a whole stock holds with an untrained network, so the work goes on (DEC-066); some details changed before any training, and the first rental trained attempts 1 to 4 (DEC-074); networks 1 to 3 passed gates 3 and 4, and the control failed gate 4 (DEC-076); what gate 6 means at the edges of the range (DEC-075) and how the largest errors of rho count (DEC-076) is open |

Its normative parent is
[../american-neural-architecture-freeze-v2.4.md](../american-neural-architecture-freeze-v2.4.md).

## Completed

Terminal. The recorded outcome — positive or negative — is a historical fact
and is never revised.

| Task | Spec | Outcome |
|---|---|---|
| 9C-C3 — PDE label-policy v2 | [active/task-9c-c3-label-policy-v2.md](active/task-9c-c3-label-policy-v2.md) | `Completed` — selected `grid_1600x800`, externally approved (DEC-025) |
| 9D — local data-holdings catalogue and integrity audit | [active/task-9d-data-holdings-audit.md](active/task-9d-data-holdings-audit.md) | `Completed` — catalogue published, admitted nothing (DEC-031) |
| 9E — CRR dataset admission | [active/task-9e-crr-dataset-admission.md](active/task-9e-crr-dataset-admission.md) | Closed **conditional and partial**: mapping-only admission approved (DEC-035); the cross-check and semantic-coverage gates were not discharged and the near-duplicate gate cannot be satisfied retroactively for this dataset version (DEC-034). Terminal for this dataset version; authorizes no training |
| 9G — American neural-pricer feasibility pilot | [active/task-9g-american-neural-pricer-pilot.md](active/task-9g-american-neural-pricer-pilot.md) | `validation_gates_failed` / `failure_to_learn` — frozen negative result (DEC-038); final partition unconsumed; `final-evaluate` forbidden under that protocol |
| 10A — fair C++ baselines and a reproducible data generator | [active/task-10a-fair-baselines-and-generator.md](active/task-10a-fair-baselines-and-generator.md) | `Completed` — baselines and dataset manifest frozen (DEC-053); label method accepted by a fresh top-level session (DEC-054); step 1 of the roadmap |
| 10B — a small network inside ALO's formula | [active/task-10b-network-inside-the-formula.md](active/task-10b-network-inside-the-formula.md) | `Completed` — the network passed every gate, and a lookup table is as good (DEC-060); accepted with conditions by a fresh top-level session (DEC-062); step 2 of the roadmap |

## Deferred / on hold

Not started, not rejected. Each states its own resumption condition; none is
work to pick up.

| Task | Spec | Resumption condition |
|---|---|---|
| 9F — private object storage and vendor ingestion | [active/task-9f-remote-data-access-plan.md](active/task-9f-remote-data-access-plan.md) | A recorded decision that the project needs machine-to-machine access to its own archive |

## Superseded

Replaced by a later decision before any work was recorded.

| Task | Spec | Replaced by |
|---|---|---|
| 9I — Architecture v2.3 transition, Phase 0 | [active/task-9i-architecture-v2-3-phase-0.md](active/task-9i-architecture-v2-3-phase-0.md) | Roadmap v2.4 and task 10A (DEC-050) |
| 9C-C2b2 — deterministic parallel/resumable generation | [active/task-9c-c2b2-parallel-resumable-generation.md](active/task-9c-c2b2-parallel-resumable-generation.md) | The generator of task 10C (DEC-063) |

## Archived exploratory line

**Task 9H — adaptive American price-model development** is not on this branch.
Its specification, attempt ledger, interim research brief, and decision entries
`DEC-041`–`DEC-048` live only on the unmerged branch
`experiment/task-9h-american-pricer-development`, archived at tag
`task-9h-v1-exploratory-pre-v2.3` (commit `3950ed0`). Nothing it produced is a
project result. The current roadmap does not carry its diagnostics or its
network forward (DEC-050).

Decision IDs `DEC-039`–`DEC-048` are reserved by that archived line and are
therefore intentionally absent from this branch's linear decision history.

## Writing a new task

Copy [TEMPLATE.md](TEMPLATE.md) to `active/task-<id>-<short-name>.md` and fill
every section. On completion, mark the spec `Completed` **in place**, update
[../project-state.md](../project-state.md), append a
[../decision-log.md](../decision-log.md) entry, and move the row in this file
from "Active" to "Completed".
