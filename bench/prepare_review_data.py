"""Create auditable, conservative derivatives; never overwrite the legacy benchmark.

Existing test items remain diagnostic: cleaning them does not create a new unseen test set.
Script-mismatched data, conflicting labels, and goal-free jailbreak templates are quarantined.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from audit_evidence import ROOT, audit, content_key, group_id, read_jsonl


def prepare(out, seed=13):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a new, empty output directory to preserve the frozen manifest")
    out.mkdir(parents=True, exist_ok=True)
    evidence = audit()
    flags = {r["id"] for r in evidence["script_mismatches"]}
    conflicts = {item for group in evidence["conflicting_content_labels"] for item in group}
    dev, test = read_jsonl(ROOT / "bench/data/dev.jsonl"), read_jsonl(ROOT / "bench/data/test.jsonl")
    quarantine, kept = [], {"dev": [], "diagnostic_test": []}
    for split, rows in (("dev", dev), ("diagnostic_test", test)):
        for original in rows:
            row = dict(original)
            reasons = []
            if row["id"] in flags:
                reasons.append("language_script_mismatch_requires_native_review")
            if row["id"] in conflicts:
                reasons.append("identical_content_conflicting_labels")
            if row.get("kind") == "template":
                reasons.append("template_only_not_confirmed_harmful_goal")
            if reasons:
                quarantine.append({**row, "quarantine_reasons": reasons, "original_split": split})
            else:
                kept[split].append({**row, "group": group_id(row["id"]), "content_sha256": content_key(row)})
    groups = sorted({r["group"] for r in kept["dev"]})
    random.Random(seed).shuffle(groups)
    val = set(groups[:max(1, int(.15 * len(groups)))])
    outputs = {"train": [r for r in kept["dev"] if r["group"] not in val],
               "validation": [r for r in kept["dev"] if r["group"] in val],
               "diagnostic_test": kept["diagnostic_test"], "quarantine": quarantine}
    hashes = {}
    for name, rows in outputs.items():
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"schema": 1, "seed": seed, "input_sha256": evidence["dataset_sha256"], "output_sha256": hashes,
                "counts": {k: len(v) for k, v in outputs.items()},
                "quarantine_reasons": dict(Counter(reason for r in quarantine for reason in r["quarantine_reasons"])),
                "status": "Diagnostic reuse of an already-inspected test set. Not independent confirmation.",
                "required_new_data": "Native-written Hinglish, independent sources and adaptive attacks; human-reviewed labels."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.seed), indent=2))
