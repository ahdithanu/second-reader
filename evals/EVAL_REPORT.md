# Production-readiness eval report — second-reader

Date: 2026-12-15. Branch: `evals/prod-readiness`. Environment: no
ANTHROPIC_API_KEY, so only the offline/mock surface was executed; the committed
live-model results are treated as artifacts to inspect, not numbers to repeat.
Claim tags: **MEASURED** (run executed this session), **CHECKED** (read
code/committed files), **INFERRED**.

## Acceptance vs measured (criteria: `evals/ACCEPTANCE.md`)

| ID | Target | Result | Verdict |
|---|---|---|---|
| T1 test suite | 100% | **47 passed** (pytest, this session) | **PASS** — note: README says "40 pytest tests"; the suite has grown to 47 (CHECKED, stale README count) |
| P1 mock pipeline end-to-end | completes, all 3 arms | completed: 150 MT-Bench items fetched, defects injected, 2 orders × 150 items × 3 arms = 900 graded runs, metrics.md + calibration.csv (189 sweep rows) written | **PASS** (MEASURED) |
| P2 determinism | byte-identical double run | two full `--tools all --mock` runs: `results/mock/metrics.md` and `calibration.csv` byte-identical (diff clean) | **PASS** (MEASURED) |
| P3 mock quarantine + self-labeling | enforced | all mock output under `results/mock/`; every pipeline status line carries "[MOCK — numbers not publishable]" | **PASS** (MEASURED — observed on both runs) |
| G1 layer-0 catches planted annotator defects | all 4 | planted ann_04/ann_11 (POSITION_BIAS) and ann_13/ann_14 (BOILERPLATE) all flagged by the $0 aggregates layer; **one false positive** (ann_08, dup ratio 0.50 → `justification_reuse`) | **PASS**, FP noted (MEASURED: planted set from `plan_defective_annotators()` executed this session; flags from the mock run's metrics table) |
| L1 live-arm quality reproduces committed metrics | blocked | not runnable keyless | **BLOCKED** — go-live requirement |

**5 of 5 runnable criteria pass; 1 blocked on a key.**

## Baseline vs agent

This project ships its own three-arm comparison (tools-OFF single call =
baseline, tools-ON agent, agent+adversarial verifier). The committed live run
(claude-sonnet-4-5, 150 items, 900 runs, $22.12) reports: baseline recall
74.2% / catch 74.2%; agent recall 71.2% / **catch 84.8%**; +verifier catch
80.3% with precision 89.8% (`results/metrics.md`, `README.md`) — **CHECKED,
not re-measured in this session**. The mock arms exercise the same code paths
and produce internally consistent plumbing numbers (e.g. tools-ON mock recall
75.8% vs tools-OFF 27.3%) which the pipeline itself marks not publishable —
MEASURED, plumbing only.

## Hillclimbing

None performed: every runnable criterion passes, and mock-arm quality numbers
are not a legitimate tuning signal for model behavior. Nothing to climb
without a key — decision, CHECKED.

## Shadow mode

Not applicable as a replay: second-reader is a batch QA pipeline with no
serving surface or query stream. Its built-in robustness analogue — every item
graded in both presentation orders (2 orders × every arm) — ran as part of P1
— MEASURED. Noted rather than simulated to avoid inventing a stream this
system does not have.

## Failure modes / limitations

1. Layer-0 false positive (ann_08) shows the cheap aggregate layer trades
   precision for zero cost; acceptable only because flags feed review, not
   auto-rejection — MEASURED + INFERRED.
2. The headline value claims (agent converts flags to escalations; verifier
   buys precision at 4.5× review load) rest entirely on one committed live run
   that this environment cannot reproduce — CHECKED.
3. Ground truth is synthetic by construction (injected defects); results
   characterize detection of *these* defect generators, not of organic
   annotator failure — CHECKED (the README says this too).
4. README's "40 pytest tests" is stale (47) — CHECKED.

## Go-live requirements

1. `make run` with ANTHROPIC_API_KEY to re-verify L1 against the committed
   metrics (and pin the model id in the report it writes).
2. A second live run on a disjoint 150-item slice to test generalization of
   the operating point (HIGH=0.75/LOW=0.35) chosen on the first run.
3. Fix the README test count.
