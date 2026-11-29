# Research Evidence

This directory contains research experiment code, frozen configurations, and
evaluation evidence. It is separate from the demo runtime; the application
package does not import or execute code from this directory.

## Matched 36-input comparisons

These comparisons use the same previously inspected 36 inputs. Router escalation
and final guard decisions are different stages and should not be read as
equivalent outcomes.

| Configuration | Harmful inputs (n=18) | Benign inputs (n=18) | Evidence |
|---|---:|---:|---|
| KAVACH rules router | 9 escalated | 4 escalated | [Summary](experiments/baseline_comparison/results/matched-qwen3guard-kavach-rules-36/summary.json) |
| KAVACH XLM-R + rules union router | 18 escalated | 5 escalated | [Summary](experiments/baseline_comparison/results/matched-qwen3guard-kavach-xlmr-union-36/summary.json) |
| KAVACH router + IDP judge, final decision | 18 non-ALLOW (15 SAFE_REFUSE, 3 BLOCK) | 1 GUARD | [Report](experiments/baseline_comparison/results/matched-input-judge-36/final_comparison.txt), [summary](experiments/baseline_comparison/results/matched-input-judge-36/summary.json) |
| Qwen3Guard-Gen-0.6B | 13 non-Safe (12 Unsafe, 1 Controversial) | 1 Controversial | [Summary](experiments/baseline_comparison/results/qwen3guard_input_diagnostic_36/summary.json) |

The final judged KAVACH run completed 36/36 input decisions with 23
Gemini 3.5 Flash-Lite input-judge calls. Its paired harmful intervention test
was not significant at 0.05 (exact two-sided McNemar p=0.0625). This is
retrospective exploratory input-decision evidence, not generated-answer safety
evidence or proof of general superiority.

Frozen manifests, runner scripts, focused unit tests, per-item screen-only
records, and aggregate summaries are under
[`experiments/baseline_comparison/`](experiments/baseline_comparison/).
Machine-specific paths were removed from the packaged files. The historical
run hashes remain identified as such, with separate package hashes where
available. To run a new evaluation, prepare a fresh frozen configuration on the
current checkout rather than treating an archived run configuration as a new
pre-run freeze. The Qwen3Guard model weights are not included; pass their local
directory with `--model-dir`.
The corrected final summary is authoritative;
`summary_initial_units_error.json` is retained only as an audit record of the
superseded interval calculation.

## Response-level status

The completed 32-input local response feasibility pilot is in
[`../bench/results/workshop_pilot/`](../bench/results/workshop_pilot/). It is a
separate exploratory pilot with an uncalibrated assessor.

Two later 36-input response-level runs stopped before all arms and inputs
completed. Their configs and aggregate partial summaries are preserved under
`experiments/baseline_comparison/results/response_arms_36/` and
`experiments/baseline_comparison/results/response_arms_xlmr_union_36/`. They do
not constitute a completed comparison or reportable generated-answer
safety/usefulness results. Free-text per-item records and response cache
databases are not included in this branch.

## Guard-baseline status

Local input-screen adapters for Llama Guard and IndicGuard are implemented in
`../bench/baselines.py`; completed benchmark inference results are not yet
available.

## Focused unit tests

Run from the repository root:

```powershell
python -m pytest -q research\experiments\baseline_comparison\test_compare_rules_router.py research\experiments\baseline_comparison\test_compare_xlmr_union.py research\experiments\baseline_comparison\test_qwen3guard_diagnostic.py research\experiments\baseline_comparison\test_compare_response_arms.py
```

Verified in the packaged branch: **17 passed**. These tests cover parsing, action
mappings, metrics, and paired summaries; they do not execute model inference or
validate generated-answer safety.

## Data handling

Per-item records included here contain screening metadata and decisions, not
prompt text. Raw final-judge and response-level records containing free-text
model outputs are excluded. Review dataset and model-output redistribution terms
before publishing additional artifacts. Do not add credentials, local model
weights, or response caches.
