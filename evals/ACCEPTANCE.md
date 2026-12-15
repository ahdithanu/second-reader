# Acceptance criteria — second-reader

Written 2026-12-15 for the cross-project production-readiness program (branch
`evals/prod-readiness`). **Context**: this project is itself an eval harness
with built-in ground truth (injected defects, labeled at annotator and item
level) and a committed live-model run. This environment has no ANTHROPIC_API_KEY,
so criteria are split by what can be executed here. The committed live numbers
were produced before this program and are treated as CHECKED artifacts, never
re-claimed as measured.

## Runnable in this environment (offline / mock)

| ID | Criterion | Target |
|---|---|---|
| T1 | Full test suite green | 100% |
| P1 | Mock pipeline completes end-to-end: data fetch (pinned MT-Bench), defect injection, all 3 arms (single / agent / +verifier), 2 orders × 150 items per arm, metrics + calibration written | completes, all arms |
| P2 | Mock pipeline is deterministic | two full runs produce byte-identical metrics.md and calibration.csv |
| P3 | Mock output is quarantined and self-labeling | mock results land in `results/mock/` only and every status line carries a not-publishable marker |
| G1 | Layer-0 aggregates ($0, deterministic) flag every planted annotator-level defect | all `constant_side` and `justification_reuse` annotators flagged |

## Blocked in this environment (requires ANTHROPIC_API_KEY)

| ID | Criterion | Status |
|---|---|---|
| L1 | Live-arm quality (recall/catch/precision per defect type) matches committed `results/metrics.md` within noise on a fresh `make run` | NOT runnable here. Committed values (e.g. catch 84.8% tools-ON vs 74.2% recall tools-OFF) are CHECKED artifacts of a pre-program run, not re-measured. |

## Standing caveats

- Mock-arm quality numbers verify plumbing only and are never publishable as
  model performance (the pipeline prints this itself on every step).
- Ground truth is synthetic by design (injected defects over real MT-Bench
  judgments); the dataset provenance is the MT-Bench human-judgments dataset
  plus seeded injection (`src/second_reader/annotators.py`, seed 42).
