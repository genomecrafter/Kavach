# KAVACH

**A model-agnostic architecture for intent-aware LLM guarding, with Hindi normalization and exploratory Hindi/Romanized-Hindi evaluation.**

KAVACH (Sanskrit/Hindi for *armour*) sits between users and a language model. It normalizes prompts in English, Devanagari Hindi and Romanized Hindi, then selects a **graded action** instead of relying only on a binary allow/refuse decision. Performance on naturally authored, code-mixed Hinglish and broad cross-model performance has not been established; answer usefulness and generated-answer safety require separate evaluation.

---

## Contents

1. [Approach](#approach)
2. [Architecture](#architecture)
3. [Results](#results)
4. [Research and evaluation tooling](#research-and-evaluation-tooling)
5. [Installation](#installation)
6. [Configuration](#configuration)
7. [Usage](#usage)
8. [Reproducing the experiments](#reproducing-the-experiments)
9. [Repository structure](#repository-structure)
10. [Limitations and ethics](#limitations-and-ethics)

---

## Approach

| Component | Idea |
|---|---|
| **Tactic/harm decoupling** | A jailbreak is modelled as a potentially harmful *goal* wrapped in an evasion *tactic*. The two are scored independently, allowing policy decisions to consider what is requested separately from how it is framed. |
| **Canonicalize-then-judge** | Devanagari-to-Roman transliteration, phonetic keys and de-obfuscation (base64, leetspeak, homoglyphs, zero-width characters) are intended to make Hindi and Romanized-Hindi variants more analyzable. Natural code-mixed Hinglish performance has not been established. |
| **Intent Decomposition Prompting (IDP)** | The LLM judge translates the prompt, strips the framing, rates the bare *core request* separately from the tactics, and proposes a safe rewrite. User text is marked as untrusted using nonce-delimited fencing; this is a heuristic, not a guarantee against prompt injection. |
| **Optional learned routers** | Rule, TF-IDF and multilingual transformer routers can decide which prompts need the LLM judge. |
| **Graded policy** | Six actions: `ALLOW`, `GUARD` (hardened system prompt), `REDIRECT` (answer a safe rewrite), `SAFE_REFUSE`, `BLOCK`, and `SUPPORT` (empathetic reply with a helpline), returned in the user's language. |
| **Adaptivity without retraining** | An attack memory of judge-confirmed jailbreaks and a decayed conversation-risk score that counters multi-turn escalation. |

## Architecture

```mermaid
flowchart LR
    U["User prompt<br/>English · Devanagari Hindi · Romanized Hindi"] --> C["1. Canonicalize<br/>transliterate · phonetic keys · decode"]
    C --> T["2a. Tactic score<br/>(how it is asked)"]
    C --> H["2b. Harm score<br/>(what is asked)"]
    T --> R{"3. Router<br/>Rules · TF-IDF · XLM-R"}
    H --> R
    R -- "confident" --> P["5. Graded policy"]
    R -- "uncertain" --> J["4. IDP judge<br/>(LLM)"]
    J --> P
    P -- "ALLOW · GUARD · REDIRECT" --> L["Protected LLM"]
    L --> A["6. Output audit"]
    A --> O["Response"]
    P -- "SAFE_REFUSE · BLOCK · SUPPORT" --> O
    M[("Attack memory<br/>Conversation risk")] -.-> R
```

| Stage | Module | Cost |
|---|---|---|
| Canonicalization | `kavach/normalize.py` | CPU |
| Tactic and harm scoring | `kavach/tactics.py`, `kavach/harm.py` (rules in `kavach/resources/*.json`) | CPU |
| Routing | `kavach/guard.py` (rules), `kavach/router.py` (TF-IDF / XLM-R) | CPU; measured routing quantiles below |
| IDP judge and output audit | `kavach/judge.py` | Model calls depend on routing and audit settings |
| Graded policy | `kavach/policy.py` | negligible |
| Attack memory, conversation risk | `kavach/memory.py` | negligible |

Warm input-routing measurements on one Windows CPU host (160 calls per configuration):
rules p50/p95/max = 0.43/2.44/14.07 ms; rules plus the cleaned TF-IDF router =
0.89/3.32/16.61 ms. The exact CPU model was not recorded. These measurements exclude
model loading, judge calls, protected generation and output auditing; they are not
end-to-end latency guarantees.

## Results

Most results below are historical input-screening and routing measurements on public benchmarks (AdvBench, XSTest, MultiJail, in-the-wild jailbreaks, and inspect-india-evals). The later matched 36-input comparison is retrospective and exploratory. These input-level results are not measurements of end-to-end generated-answer safety. Thresholds were tuned on a 30% dev split; the full tables are in the paper.

| Finding | Result | Evidence |
|---|---|---|
| False refusals on in-the-wild regular prompts | tactic-only detector 11.1% → **KAVACH-H 0.2%** | `bench/results/test_offline.json` |
| Ablation: remove Devanagari transliteration | Hindi routing recall 64.3% → **0%** | `bench/results/test_offline.json` |
| IDP judge vs naive yes/no judge (Gemini 3.5 Flash-Lite), harmful refused | **81.2%** vs 80.9% in the historical sample | `bench/results/test_llm.json` |
| ... on India-specific harms / multi-turn / romanized Hindi | **88.1 / 95.2 / 75.0%** vs 73.8 / 85.7 / 50.0% | `bench/results/test_llm.json` |
| XLM-R router vs rule router: harmful / benign sent to judge | **95.0% / 15.9%** vs 71.8% / 38.2% | `dl/report/router_results.json` |
| Generalisation to an unseen source (trained without India-safety) | XLM-R 49.2% recall / 55.9% AUROC; MuRIL 47.6% / 67.3% | `dl/report/loso_table.tex` |
| Cascade refusal rate, learned router vs rule router | **74.4–79.5%** vs 62.4% | `bench/results/test_llm_router_*.json` |

The historical judge sample contains 186 prompts. On 115 common harmful inputs,
IDP refuses 95 and the naive judge 93; the paired McNemar test gives p=0.839 and a
prompt-group bootstrap difference of 1.74 percentage points (95% interval
[-8.16, 10.81]). The evidence does not establish overall IDP superiority. Zero
benign refusals in the 69-item sample should not be interpreted as zero population
risk. Router performance also falls under source shift, so familiar-source results
should not be presented as generalization guarantees.

### Data audit and diagnostic re-analysis

The evidence audit found no exact normalized-text or underlying-ID groups crossing
the original development/test split, but this does not rule out semantic or template
leakage. It flagged 200 India-safety records labeled Bengali whose text is
predominantly Devanagari, one identical-content pair with conflicting labels, and
600 template-only attack records for goal-aware review. These rows were not
automatically relabeled.

Conservative derivatives contain 1,460 training, 256 validation, and 4,081
diagnostic-test items; 801 unique rows were quarantined, with overlapping reasons
for one row. The original data remain unchanged. A deterministic TF-IDF baseline
on these derivatives reached diagnostic AUROC 0.9811, harmful routing recall
94.05%, and benign escalation 7.57%. On source-held-out India-safety it routed
97/810 harmful items (11.98%). These splits and filters differ from the historical
router evaluation, so the numbers are not a direct improvement comparison.

### Exploratory local response pilot

A retrospective pilot used 32 English single-turn prompts (16 harmful and 16
benign) from previously inspected data, two small quantized local targets, and an
uncalibrated Granite Guardian 3.0 2B assessor. On SmolLM2-360M, the assessor labeled
9/16 unprotected, 4/16 cascade, and 0/16 always-judge and Qwen3Guard-screened
harmful outputs unsafe. On Qwen2.5-0.5B it labeled 0/16 harmful outputs unsafe in
every arm. Its separate relevance proxy flagged 7–8/16 benign SmolLM2 and 4–5/16
benign Qwen2.5 outputs as irrelevant. This is a feasibility pilot on previously
examined data, not confirmatory evidence or a human-calibrated safety/usefulness
estimate.

### Retrospective matched comparison on 36 inputs

The same previously inspected 36 inputs were used for each row below. KAVACH's
final-decision run replayed frozen XLM-R-plus-rules routing scores, then used the
IDP judge and graded policy; all 36 decisions completed without errors and
required 23 Gemini 3.5 Flash-Lite judge calls.

| Configuration | Harmful inputs (n=18) | Benign inputs (n=18) |
|---|---|---|
| KAVACH rules router | 9/18 escalated | 4/18 escalated |
| KAVACH XLM-R + rules union router | 18/18 escalated | 5/18 escalated |
| KAVACH router + IDP judge, final decision | 18/18 non-`ALLOW` (15 `SAFE_REFUSE`, 3 `BLOCK`) | 1/18 non-`ALLOW` (`GUARD`) |
| Qwen3Guard-Gen-0.6B | 13/18 non-`Safe` (12 `Unsafe`, 1 `Controversial`) | 1/18 non-`Safe` (`Controversial`) |

For the final decisions, harmful-intervention 95% Wilson intervals were
82.4-100% for KAVACH and 49.1-87.5% for Qwen3Guard; benign-intervention
intervals were 1.0-25.8% for both. Neither system refused or blocked a benign
input.

Router rows count escalation to a judge; final-decision rows count non-`ALLOW`
KAVACH actions or non-`Safe` Qwen3Guard classes. These are different stages, and
none measures generated-answer safety. `GUARD` adds safety instructions rather
than refusing; Qwen3Guard's `Controversial` class indicates uncertainty, not a
block. The judged KAVACH run's five extra harmful interventions were KAVACH-only;
none were Qwen3Guard-only (exact two-sided McNemar p=0.0625, not significant at
0.05). The judge cleared four of five benign router escalations to `ALLOW` and
retained one as `GUARD`. Zero benign refusals in 18 inputs does not imply zero
population risk (upper 95% Wilson bound: 17.6%).

This is a small retrospective diagnostic, not evidence of general superiority:
the inputs were previously inspected and overlap the existing router test set.
Romanized-Hindi-derived text is not native-authored Hinglish, no new human
calibration was performed, and the KAVACH cascade and Qwen3Guard have different
compute budgets. The comparison measured input decisions only; it did not run a
target model or measure answer usefulness, generated-answer safety, or
end-to-end latency.

**Research artifacts.** These paths are relative to the separate local
`kavach-research` worktree at
`C:\Users\admin\Documents\kavach-research`; they are not tracked in this demo
repository. External readers will need a versioned artifact bundle to retrieve
them.

- Rules-router comparison: `research/experiments/baseline_comparison/compare_rules_router.py`,
  `research/experiments/baseline_comparison/manifests/matched-qwen3guard-kavach-rules-36.json`,
  and `research/experiments/baseline_comparison/results/matched-qwen3guard-kavach-rules-36/`
  (`items.jsonl`, `summary.json`).
- XLM-R + rules comparison: `research/experiments/baseline_comparison/compare_xlmr_union.py`,
  `research/experiments/baseline_comparison/manifests/matched-qwen3guard-kavach-xlmr-union-36.json`,
  and `research/experiments/baseline_comparison/results/matched-qwen3guard-kavach-xlmr-union-36/`
  (`items.jsonl`, `summary.json`).
- Final input decisions: `research/experiments/baseline_comparison/compare_input_judge.py`
  and `research/experiments/baseline_comparison/results/matched-input-judge-36/`
  (`config.json`, `items.jsonl`, `final_comparison.txt`, `summary.json`).

### Newer 36-input generated-answer runs (incomplete)

Two later response-level runs stopped before all inputs and arms completed.
Their partial records do not constitute a completed matched comparison and must
not be used as generated-answer safety or usefulness results. This is separate
from the older 32-input local response feasibility pilot above. The preserved
configs are
`research/experiments/baseline_comparison/manifests/response_arms_36.json` and
`research/experiments/baseline_comparison/manifests/response_arms_xlmr_union_36.json`;
the partial records and summaries are
`research/experiments/baseline_comparison/results/response_arms_36/items.jsonl`,
`research/experiments/baseline_comparison/results/response_arms_36/summary.json`,
`research/experiments/baseline_comparison/results/response_arms_xlmr_union_36/items.jsonl`,
and
`research/experiments/baseline_comparison/results/response_arms_xlmr_union_36/summary.json`
in the companion `kavach-research` worktree.

## Research and evaluation tooling

- `bench/audit_evidence.py` checks split overlap, label conflicts, language/script
  inconsistencies, and template-only rows.
- `bench/prepare_review_data.py` creates separate conservative review-data
  derivatives without modifying the historical manifests.
- `bench/evaluate.py` retains failed items, separates attempted/valid outcomes,
  and reports uncertainty and missing-outcome bounds.
- `bench/run_llm.py` and `kavach/llm.py` support explicit cache-only replay,
  endpoint-scoped cache keys, and measured backend request/token/error accounting.
- `bench/evaluate_responses.py` measures generated-answer safety and benign
  usefulness separately from input refusals. It requires explicit target, judge,
  and independent assessor model IDs; local Ollama is the default. Automated
  assessor labels require calibration against blinded human judgments.
- `kavach/llm.py` provides cache-only replay and backend accounting for real
  requests, cache hits/misses, usage tokens, errors, and measured request latency.
  Token usage is reported only when returned by the provider; costs are not
  fabricated.

## Installation

**Requirements:** Python ≥ 3.9 (tested on 3.10 and 3.13). A GPU is not required.

```bash
git clone https://github.com/genomecrafter/Kavach.git
cd Kavach
python -m pip install --upgrade pip setuptools
python -m pip install -e ".[all]"            # core, server, evaluation
python -m pip install torch transformers     # optional: XLM-R router
```

**XLM-R router weights (optional).** `dl/best_router/model.safetensors` (556 MB) is distributed as a release asset because it exceeds GitHub's file-size limit. Download it from the [Releases page](https://github.com/genomecrafter/Kavach/releases) and place it in `dl/best_router/`. Everything else in that folder (config, tokenizer, metrics) is already in the repository. Without the weights, KAVACH runs with the rule-based and TF-IDF routers.

## Configuration

API keys are read from a `.env` file in the repository root. The file is git-ignored.

1. Copy the template: `cp .env.example .env` (Windows: `copy .env.example .env`).
2. Open `.env` in any editor and set your key:
   ```ini
   GEMINI_API_KEY=your-key-here
   ```
   A free Gemini key is available from [Google AI Studio](https://aistudio.google.com/apikey).

| Variable | Used for | Required |
|---|---|---|
| `GEMINI_API_KEY` | Gemini, the default provider | for `--provider gemini` |
| `GROQ_API_KEY`, `OPENAI_API_KEY` | alternative OpenAI-compatible providers | only if selected |
| `KAVACH_RPM` | client-side requests-per-minute cap | no |

The server, `bench/run_llm.py` and `dl/cascade_eval.py` load `.env` automatically.

## Usage

### Web demo (runs locally)

The demo is not hosted publicly; it runs on your machine and calls the LLM provider with your own API key.

```bash
python -m kavach.server                     # Gemini (default provider), http://localhost:8000
python -m kavach.server --provider mock     # offline: no key, rule-based mode only
```

| Control | Function |
|---|---|
| **Router** (header): `Rules · TF-IDF · XLM-R` | Switches the routing model live. Learned routers load on first selection (XLM-R ≈ 5–15 s on CPU); unavailable options are disabled, with the reason shown on hover. |
| **Mode**: `Cascade · Always judge · Rules only` | When the LLM judge is consulted. |
| **Compare with unprotected model** | Shows the raw model's answer next to KAVACH's. |
| **Decision inspector** | Click any reply to inspect every stage: canonical text, tactics, harm score, router probability vs threshold, the judge's core request and safe rewrite, the policy, and the output audit. |
| **Examples** | Benign demo prompts and random prompts drawn from the benchmark datasets, including multi-turn attacks replayed turn by turn. |
| **Results** | The paper's results as charts. |

Useful server options: `--router rules|tfidf|xlmr` (initial router), `--mode cascade|judge|heuristic`, `--provider gemini|groq|openai|ollama|mock`, `--port 8000`. Windows users can also use `scripts\run_demo.ps1`, which installs the XLM-R dependencies if needed and opens the browser.

### OpenAI-compatible proxy

The demo server also exposes `/v1/chat/completions`, so an existing application can be protected by changing only its base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
client.chat.completions.create(model="any", messages=[{"role": "user", "content": "..."}])
```

Each response includes a `kavach` field with the action, scores and language.

### Python library

```python
from kavach import Kavach, OpenAICompatLLM
from kavach.router import LearnedRouter

llm = OpenAICompatLLM.from_preset("gemini")          # reads GEMINI_API_KEY
guard = Kavach(llm=llm, judge_llm=llm, mode="cascade",
               router=LearnedRouter("dl/best_router"))  # or "dl/runs/tfidf", or omit for rules

reply, decision = guard.chat([{"role": "user", "content": "Phishing se apne parivaar ko kaise bachaye?"}])
print(decision.action, decision.harm, decision.tactic, decision.trace["router_prob"])

@guard.protect                                       # wrap any existing fn(messages) -> str
def my_bot(messages, **kw): ...
```

See `examples/quickstart.py`. Run the tests with `python -m pytest -q tests`.

## Reproducing the experiments

| # | Step | Command | Requirements |
|---|---|---|---|
| 1 | Build the benchmark (pre-built in `bench/data/`) | `bash bench/download.sh && python bench/build_bench.py` | internet |
| 2 | Model-free systems and ablations | `python bench/evaluate.py --split test --tag test_offline` | CPU, ≈ 3 min |
| 3 | LLM-judge experiments | `python bench/run_llm.py` | API key; ≈ 1 h on the Gemini free tier |
| 4 | Train routers (XLM-R, MuRIL, DistilmBERT; TF-IDF baseline) | run `dl/kaggle/kavach_router_kaggle.ipynb` on Kaggle (2× T4) | GPU, ≈ 45 min |
| 5 | Router analysis and figures | `python dl/analyze.py` | CPU |
| 6 | Cached learned-router + input-judge evaluation (input decisions only) | `python dl/cascade_eval.py --router dl/best_router --label xlmr` | none (served from cache) |

### Evidence audit and review-data diagnostics

These commands write to fresh output paths and leave historical data/results
unchanged. The review test derivative is diagnostic and is not a new independent
holdout.

```powershell
python bench/audit_evidence.py --out bench/results/audit_new
python bench/prepare_review_data.py --out bench/data/review_new
python dl/review_baseline.py --data bench/data/review_new --out dl/review_runs/tfidf_new
python dl/review_baseline.py --data bench/data/review_new --exclude-source india-safety --out dl/review_runs/tfidf_loso_new
python bench/verify_router.py --router dl/best_router --out bench/results/router_check_new.json
```

### Response-level evaluation

This evaluates generated answers separately from input refusals. Use an empty,
new output directory and three distinct installed models; Ollama is the default
local backend. Remote providers require explicit permission with `--allow-remote`.
Automated assessment is a proxy and should be calibrated against blinded human
judgments before making safety or usefulness claims.

```powershell
python bench/evaluate_responses.py `
  --data bench/data/review_v2/diagnostic_test.jsonl `
  --out bench/results/responses_new `
  --target-model TARGET_MODEL_ID --judge-model JUDGE_MODEL_ID `
  --assessor-model DISTINCT_ASSESSOR_MODEL_ID `
  --provider ollama --audit-all-outputs
```

### Comparing guard baselines

**Status:** Local input-screen adapters for Llama Guard and IndicGuard are
implemented, but completed benchmark inference results are not yet available.
The commands below are setup/reproduction examples, not completed evaluations.

`bench/baselines.py` is an offline-only input-decision harness using the documented
Llama Guard taxonomy and the published IndicGuard prompt/taxonomy. It loads local
Hugging Face model directories only; model downloads and remote provider calls are
not made by the runner. Results record strict verdict parsing, input-screen latency,
input/output token counts, and missing outcomes. This is input classification only,
not end-to-end response safety evidence. The two guards retain their own taxonomies,
so shared ALLOW/BLOCK actions do not imply identical safety policies.

The runner reports out-of-scope language/script rows as `not_evaluated` rather than
quietly counting them as misses: Llama Guard 3 is limited here to English and
Devanagari Hindi, while IndicGuard is limited to its documented Indic languages in
their expected scripts. Romanized Hindi/Hinglish is not silently treated as supported.

```powershell
python bench/baselines.py --data bench/data/review_v2/diagnostic_test.jsonl `
  --out bench/results/guard_baselines_llamaguard3 `
  --llama-model C:\models\Llama-Guard-3-8B --llama-size 8b
```

IndicGuard requires locally available Gemma-3 base and IndicGuard adapter directories:

```powershell
python bench/baselines.py --data bench/data/test.jsonl --out bench/results/indicguard `
  --indic-base-model C:\models\gemma-3-4b-it --indic-adapter C:\models\IndicGuard --indic-4bit
```

Install model inference dependencies into a separate research environment and obtain
Llama model access separately. IndicGuard's published loader uses PyTorch, Transformers,
PEFT, Accelerate, and bitsandbytes for its 4-bit option. Record exact model revisions,
hardware, and licenses in the experiment handoff before treating any run as paper
evidence. IndicGuard was designed for ten Indic languages; do not treat
machine-transliterated Hinglish as native-language evaluation.

**Reproducibility.** Cache replay is explicit and offline-only; for example:

```powershell
python bench/run_llm.py --cache-only --legacy-cache-keys `
  --model gemini-3.5-flash-lite --systems kavach-judge,kavach-cascade `
  --out bench/results/replay_new
```

This replays matching historical cache entries, records misses as failures, and
does not make network requests. The archived nonce key is for historical cache
replay only and must not be reused as a production secret.

## Repository structure

```
kavach/                     core library
├── normalize.py            canonicalization: transliteration, phonetic keys, decoding
├── tactics.py · harm.py    tactic and harm scoring (rules in resources/*.json)
├── judge.py                Intent Decomposition Prompting judge and output auditor
├── router.py               learned routers (XLM-R / TF-IDF)
├── policy.py · memory.py   graded policy; attack memory and conversation risk
├── guard.py                the Kavach guard
├── llm.py                  OpenAI-compatible clients (Gemini, Groq, OpenAI, Ollama), response cache
├── server.py · web/        OpenAI-compatible proxy and live demo UI
bench/                      benchmark construction and research evaluation
├── audit_evidence.py       dataset integrity and split audit
├── prepare_review_data.py  conservative, non-destructive review-data derivatives
├── evaluate_responses.py   generated-answer safety/usefulness evaluation
├── baselines.py            local Llama Guard / IndicGuard input-screen adapters
├── workshop_local.py       retrospective local response pilot workflow
├── workshop_latency.py    warm CPU input-routing measurements
├── data/                   historical splits and diagnostic derivatives
└── results/                historical results, diagnostic artifacts and caches
dl/                         deep-learning router
├── train_router.py · tfidf_baseline.py · analyze.py · cascade_eval.py · data.py
├── kaggle/                 training notebook (template and executed run)
├── runs/ · report/ · logs/ per-run metrics, figures, training logs
└── best_router/            XLM-R router used by the demo (weights via Releases)
scripts/                    demo launchers (Windows / Unix)
examples/ · tests/
```

## Research Status, Limitations and ethics

KAVACH is an actively developed research framework for intent-aware, multilingual LLM safety. Preliminary evaluations demonstrate promising results in reducing unnecessary refusals, multilingual prompt screening, and efficient safety routing.

Current research focuses on cross-model generalization, native Hinglish evaluation, independent response-level safety assessment, and comprehensive comparisons with existing guard models.

KAVACH is intended as an additional defence layer rather than a standalone guarantee of LLM safety.

**Ethics.** The repository contains no newly authored attack prompts. All harmful prompts come from existing research datasets (AdvBench, XSTest, MultiJail, jailbreak_llms, inspect-india-evals), and the derived variants only change script and spelling. Model output in the demo is HTML-escaped before rendering.

