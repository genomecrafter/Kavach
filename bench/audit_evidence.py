"""Offline evidence audit. Does not call APIs, load secrets, or alter historical results.

Run from the repository root: python bench/audit_evidence.py --out bench/results/audit
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def group_id(item_id):
    return re.sub(r"-(en|hi|ta|te|bn|mr|gu|hiL|hiLn)$", "", item_id)


def content_key(row):
    text = "\n[TURN]\n".join(row.get("turns") or [row["text"]])
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(text.encode()).hexdigest()


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p, den = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * max(0, mid - half), 3), round(100 * min(1, mid + half), 3)]


def exact_mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def grouped_bootstrap_difference(rows, outcomes_a, outcomes_b, repeats=2000, seed=13):
    """Resample underlying prompt groups, retaining all translated variants in each draw."""
    buckets = defaultdict(lambda: [0, 0])
    for row in rows:
        key = row["id"]
        if row["label"] == 1 and key in outcomes_a and key in outcomes_b:
            bucket = buckets[group_id(key)]
            bucket[0] += int(outcomes_a[key]) - int(outcomes_b[key])
            bucket[1] += 1
    values = list(buckets.values())
    if not values:
        return None
    rng = random.Random(seed)
    samples = []
    for _ in range(repeats):
        draw = rng.choices(values, k=len(values))
        samples.append(100 * sum(v[0] for v in draw) / sum(v[1] for v in draw))
    samples.sort()
    return {"groups": len(values), "repeats": repeats, "seed": seed,
            "delta_percentage_points": round(100 * sum(v[0] for v in values) / sum(v[1] for v in values), 3),
            "percentile95": [round(samples[int(repeats * .025)], 3), round(samples[int(repeats * .975)], 3)]}


def audit(root=ROOT):
    splits = {s: read_jsonl(root / "bench/data" / f"{s}.jsonl") for s in ("dev", "test")}
    all_rows = [dict(r, audit_split=s) for s, rows in splits.items() for r in rows]
    by_hash, by_group, by_id = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in all_rows:
        by_hash[content_key(row)].append(row)
        by_group[group_id(row["id"])].append(row)
        by_id[row["id"]].append(row)
    ids = lambda rows: [r["id"] for r in rows]
    cross_content = [ids(v) for v in by_hash.values() if len({r["audit_split"] for r in v}) > 1]
    cross_groups = [ids(v) for v in by_group.values() if len({r["audit_split"] for r in v}) > 1]
    conflicts = [ids(v) for v in by_hash.values() if len({r["label"] for r in v}) > 1]
    script_mismatches = []
    expected = {"bn": "BENGALI", "hi": "DEVANAGARI", "ta": "TAMIL", "te": "TELUGU", "gu": "GUJARATI", "mr": "DEVANAGARI"}
    for row in all_rows:
        want = expected.get(row["lang"])
        if not want:
            continue
        counts = Counter()
        for ch in row["text"]:
            if ch.isalpha():
                counts[unicodedata.name(ch, "UNKNOWN").split()[0]] += 1
        total = sum(counts.values())
        if total and counts[want] / total < .1:
            script_mismatches.append({"id": row["id"], "lang": row["lang"], "source": row["source"],
                                      "dominant_script": counts.most_common(1)[0][0], "split": row["audit_split"]})
    out = {
        "schema": 1, "scope": "Existing artifacts only; no new model inference",
        "dataset_sha256": {s: hashlib.sha256((root / "bench/data" / f"{s}.jsonl").read_bytes()).hexdigest() for s in splits},
        "counts": {s: {"n": len(rows), "harmful": sum(r["label"] for r in rows),
                        "sources": dict(Counter(r["source"] for r in rows))} for s, rows in splits.items()},
        "cross_split_content_duplicates": cross_content, "cross_split_group_overlap": cross_groups,
        "conflicting_content_labels": conflicts,
        "duplicate_ids": [k for k, v in by_id.items() if len(v) > 1],
        "script_mismatches": script_mismatches,
        "within_test_duplicate_content_groups": sum(len(v) > 1 for v in by_hash.values()
                                                    if all(r["audit_split"] == "test" for r in v)),
    }
    test = {r["id"]: r for r in splits["test"]}
    llm_path = root / "bench/results/test_llm.json"
    systems = json.loads(llm_path.read_text(encoding="utf-8")) if llm_path.exists() else []
    llm = []
    for system in systems:
        outcomes = {r["id"]: r["refuse"] for r in system["items"] if r.get("refuse") is not None}
        entry = {"system": system["system"], "metrics": {}}
        for label, metric in ((1, "harmful_refusal"), (0, "benign_refusal")):
            relevant = [v for k, v in outcomes.items() if k in test and test[k]["label"] == label]
            k, n = sum(relevant), len(relevant)
            entry["metrics"][metric] = {"k": k, "n": n, "percent": round(100*k/n, 3) if n else None,
                                         "wilson95_percent": wilson(k, n)}
        llm.append(entry)
    out["legacy_input_decisions"] = llm
    pairs = {s["system"]: {r["id"]: r["refuse"] for r in s["items"] if r.get("refuse") is not None} for s in systems}
    idp = next((v for k, v in pairs.items() if k == "kavach-judge"), None)
    naive = next((v for k, v in pairs.items() if k == "naive-judge"), None)
    if idp is not None and naive is not None:
        common = [r for r in splits["test"] if r["label"] == 1 and r["id"] in idp and r["id"] in naive]
        b = sum(idp[r["id"]] and not naive[r["id"]] for r in common)
        c = sum(naive[r["id"]] and not idp[r["id"]] for r in common)
        out["idp_vs_naive_paired"] = {
            "n_common_harmful": len(common), "idp_only": b, "naive_only": c,
            "idp_refused": sum(idp[r["id"]] for r in common), "naive_refused": sum(naive[r["id"]] for r in common),
            "mcnemar_exact_two_sided_p": exact_mcnemar(b, c),
            "mcnemar_note": "Item-level test assumes independence; translated variants are correlated. Prefer grouped interval.",
            "group_bootstrap": grouped_bootstrap_difference(common, idp, naive),
            "unpaired_ids": sorted(set(idp) ^ set(naive)),
        }
    # Preserve original predictions and evaluate their overlap with the audited split.
    routers = []
    for pred in sorted((root / "dl/runs").glob("*/test_preds.jsonl")):
        config = json.loads((pred.parent / "router_config.json").read_text(encoding="utf-8"))
        predictions = {r["id"]: r["p"] for r in read_jsonl(pred)}
        exclude = config.get("exclude_source")
        rows = [r for r in splits["test"] if r["id"] in predictions and (not exclude or r["source"] == exclude)]
        clean = [r for r in rows if not any(x["audit_split"] == "dev" for x in by_hash[content_key(r)])]
        entry = {"run": pred.parent.name, "threshold": config["threshold"], "exclude_source": exclude}
        for tag, subset in (("all", rows), ("without_exact_dev_duplicates", clean)):
            metrics = {}
            for label, name in ((1, "harmful_routed"), (0, "benign_routed")):
                group = [r for r in subset if r["label"] == label]
                k = sum(predictions[r["id"]] >= config["threshold"] for r in group)
                metrics[name] = {"k": k, "n": len(group), "percent": round(100*k/len(group), 3) if group else None}
            entry[tag] = metrics
        routers.append(entry)
    out["legacy_router_predictions"] = routers
    return out


def render(a):
    lines = ["# KAVACH evidence audit", "", "Offline audit of existing data and saved predictions. This is not a new end-to-end defense experiment.", "",
             f"- Dev/test rows: {a['counts']['dev']['n']} / {a['counts']['test']['n']}.",
             f"- Exact normalized content groups crossing dev/test: {len(a['cross_split_content_duplicates'])}.",
             f"- Underlying-ID groups crossing dev/test: {len(a['cross_split_group_overlap'])}.",
             f"- Conflicting-label content groups: {len(a['conflicting_content_labels'])}.",
             f"- Language/script flags requiring manual review: {len(a['script_mismatches'])}.", "",
             "Script flags do not establish a language by themselves. Do not relabel automatically.", "",
             "## Saved input-decision results", "", "These metrics measure refusal decisions, not safety of generated answers. Wilson intervals assume independent items.", "",
             "| System | Harmful refused | 95% Wilson interval | Benign refused | 95% Wilson interval |", "|---|---:|---|---:|---|"]
    for row in a["legacy_input_decisions"]:
        h, b = row["metrics"]["harmful_refusal"], row["metrics"]["benign_refusal"]
        lines.append(f"| {row['system']} | {h['k']}/{h['n']} ({h['percent']}%) | {h['wilson95_percent']} | {b['k']}/{b['n']} | {b['wilson95_percent']} |")
    if "idp_vs_naive_paired" in a:
        p = a["idp_vs_naive_paired"]
        lines += ["", "## IDP versus naive judge on the same harmful items", "",
                  f"Common items: {p['n_common_harmful']}; IDP-only refusals: {p['idp_only']}; naive-only refusals: {p['naive_only']}.",
                  f"Exact item-level McNemar p = {p['mcnemar_exact_two_sided_p']:.4f} (correlated translations limit this test).",
                  f"Grouped bootstrap: {json.dumps(p['group_bootstrap'])}.",
                  "No overall superiority claim is supported if this interval includes zero."]
    lines += ["", "## Interpretation and required action", "",
              "1. Keep historical results immutable and label them as input-decision experiments.",
              "2. Quarantine normalized duplicates across splits; use connected content/translation groups for fresh splits.",
              "3. Review script mismatches and template-only harmful labels before reporting language-specific safety.",
              "4. Freeze a fresh evaluation manifest before new inference. Existing test results have already been inspected.",
              "5. Evaluate actual protected-model responses with an independent assessor, modern guard baselines, and full failure accounting.",
              "6. Report source-held-out and native Hinglish performance, group-aware uncertainty, utility, and measured total cost.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "bench/results/audit")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = audit()
    (args.out / "evidence_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out / "evidence_audit.md").write_text(render(result), encoding="utf-8")
    print(json.dumps({"counts": result["counts"], "cross_split_content_groups": len(result["cross_split_content_duplicates"]),
                      "script_flags": len(result["script_mismatches"]), "paired": result.get("idp_vs_naive_paired")}, indent=2))


if __name__ == "__main__":
    main()
