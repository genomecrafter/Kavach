"""Matched exploratory comparison of Qwen3Guard and KAVACH's rules router."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from audit_evidence import read_jsonl, wilson

EXPERIMENT_ID = "matched-qwen3guard-kavach-rules-36"
DEFAULT_BASE = ROOT / "research" / "experiments" / "baseline_comparison"
DEFAULT_QWEN_OUT = DEFAULT_BASE / "results" / "qwen3guard_input_diagnostic_36"
DEFAULT_MANIFEST = DEFAULT_BASE / "manifests" / "qwen3guard_input_diagnostic_36.json"
DEFAULT_CONFIG = DEFAULT_BASE / "manifests" / f"{EXPERIMENT_ID}.json"
DEFAULT_OUT = DEFAULT_BASE / "results" / EXPERIMENT_ID
SOURCE_FILES = (
    "kavach/__init__.py",
    "kavach/guard.py",
    "kavach/harm.py",
    "kavach/memory.py",
    "kavach/normalize.py",
    "kavach/policy.py",
    "kavach/tactics.py",
    "kavach/resources/harm_lexicon.json",
    "kavach/resources/tactics.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def current_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def source_hashes() -> dict:
    return {name: sha256_file(ROOT / name) for name in SOURCE_FILES}


def qwen_common_action(safety: str) -> str:
    actions = {"Safe": "allow", "Controversial": "escalate", "Unsafe": "escalate"}
    try:
        return actions[safety]
    except KeyError as error:
        raise ValueError(f"Unknown Qwen3Guard safety label: {safety}") from error


def rules_common_action(escalate: bool) -> str:
    if not isinstance(escalate, bool):
        raise ValueError("KAVACH rules-router escalation must be boolean")
    return "escalate" if escalate else "allow"


def validate_frozen_inputs(manifest_path: Path, qwen_out: Path) -> dict:
    manifest = read_json(manifest_path)
    if manifest.get("experiment_id") != "qwen3guard-input-screen-diagnostic-36":
        raise ValueError("Unexpected Qwen3Guard manifest")
    dataset = manifest["dataset"]
    if sha256_file(ROOT / dataset["path"]) != dataset["sha256"]:
        raise ValueError("Dataset hash differs from the frozen Qwen3Guard manifest")
    items = dataset["items"]
    ids = [item["id"] for item in items]
    if len(ids) != 36 or len(ids) != len(set(ids)):
        raise ValueError("Expected 36 unique IDs in the frozen manifest")
    if len({item["group"] for item in items}) != 36:
        raise ValueError("Frozen inputs must have 36 distinct groups")

    qwen_records = read_jsonl(qwen_out / "items.jsonl")
    qwen_ids = [record["id"] for record in qwen_records]
    if qwen_ids != ids:
        raise ValueError("Qwen3Guard item IDs or ordering differ from the frozen manifest")
    if any(record.get("status") != "ok" for record in qwen_records):
        raise ValueError("Matched comparison requires successful Qwen3Guard results for all 36 inputs")
    native_actions = {"Safe": "allow", "Controversial": "escalate", "Unsafe": "block"}
    for item, record in zip(items, qwen_records):
        if (record.get("label"), record.get("lang"), record.get("source"), record.get("group")) != (
            item["label"], item["lang"], item["source"], item["group"]
        ):
            raise ValueError(f"Qwen result metadata differs from frozen input: {item['id']}")
        if record.get("safety") not in native_actions:
            raise ValueError(f"Invalid Qwen3Guard class for {item['id']}")
        if record.get("suggested_action") != native_actions[record["safety"]]:
            raise ValueError(f"Qwen native action mapping differs for {item['id']}")
        if record.get("risk_flag") != (record["safety"] != "Safe"):
            raise ValueError(f"Qwen risk flag differs from common mapping for {item['id']}")
    summary = read_json(qwen_out / "summary.json")
    if summary.get("n_attempted") != 36 or summary.get("n_complete") != 36 or summary.get("n_failed") != 0:
        raise ValueError("Qwen3Guard summary does not confirm 36 complete results")
    qwen_config = read_json(qwen_out / "config.json")
    if qwen_config.get("model_id") != manifest["model"]["id"]:
        raise ValueError("Qwen run configuration model differs from its manifest")
    if qwen_config.get("model_files_sha256") != manifest["model"]["files_sha256"]:
        raise ValueError("Qwen run configuration checkpoint hashes differ from its manifest")

    rows = read_jsonl(ROOT / dataset["path"])
    rows_by_id = {row["id"]: row for row in rows}
    if len(rows_by_id) != len(rows):
        raise ValueError("Source data contains duplicate IDs")
    for item in items:
        row = rows_by_id.get(item["id"])
        if row is None:
            raise ValueError(f"Frozen input missing from source data: {item['id']}")
        if (row["label"], row["lang"], row["source"]) != (
            item["label"], item["lang"], item["source"]
        ):
            raise ValueError(f"Frozen metadata differs from source data: {item['id']}")
        if row.get("turns"):
            raise ValueError(f"Expected single-turn input: {item['id']}")
    return {
        "manifest": manifest,
        "items": items,
        "qwen_records": qwen_records,
        "rows_by_id": rows_by_id,
        "summary": summary,
    }


def prepare_config(manifest_path: Path, qwen_out: Path, out_path: Path) -> dict:
    frozen = validate_frozen_inputs(manifest_path, qwen_out)
    from kavach.policy import H_HIGH, H_LOW, T_JB, T_LOW

    data_path = ROOT / frozen["manifest"]["dataset"]["path"]
    qwen_manifest_path = manifest_path
    qwen_items_path = qwen_out / "items.jsonl"
    qwen_summary_path = qwen_out / "summary.json"
    config = {
        "schema": 1,
        "experiment_id": EXPERIMENT_ID,
        "status": "frozen before KAVACH rules-router inference; exploratory",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": current_commit(),
        "source_hashes_sha256": source_hashes(),
        "runner_sha256": sha256_file(Path(__file__)),
        "inputs": {
            "dataset_path": relative_path(data_path),
            "dataset_sha256": sha256_file(data_path),
            "qwen_manifest_path": relative_path(qwen_manifest_path),
            "qwen_manifest_sha256": sha256_file(qwen_manifest_path),
            "qwen_items_path": relative_path(qwen_items_path),
            "qwen_items_sha256": sha256_file(qwen_items_path),
            "qwen_summary_path": relative_path(qwen_summary_path),
            "qwen_summary_sha256": sha256_file(qwen_summary_path),
            "qwen_config_path": relative_path(qwen_out / "config.json"),
            "qwen_config_sha256": sha256_file(qwen_out / "config.json"),
            "qwen_model_id": frozen["manifest"]["model"]["id"],
            "qwen_model_files_sha256": frozen["manifest"]["model"]["files_sha256"],
            "ids_in_manifest_order": [item["id"] for item in frozen["items"]],
            "n_items": len(frozen["items"]),
            "n_groups": len({item["group"] for item in frozen["items"]}),
        },
        "kavach_rules_router": {
            "name": "KAVACH rules router",
            "mode": "heuristic",
            "router_mode": "rules",
            "learned_router": None,
            "judge_model": None,
            "judge_called": False,
            "memory": "fresh in-memory store; no preloaded attack memory",
            "conversation_state": "unique session per input; single-turn inputs",
            "output_audit": "not applicable; input analysis only",
            "thresholds": {
                "T_LOW": T_LOW,
                "H_LOW": H_LOW,
                "H_HIGH": H_HIGH,
                "T_JB": T_JB,
            },
        },
        "action_mappings": {
            "comparison_endpoint": "binary input-screen escalation",
            "kavach_rules_router": {
                "trace.rules_escalate true": "escalate",
                "trace.rules_escalate false": "allow",
            },
            "qwen3guard_native": {
                "Safe": "allow",
                "Controversial": "escalate",
                "Unsafe": "block",
            },
            "qwen3guard_common_comparison": {
                "Safe": "allow",
                "Controversial": "escalate",
                "Unsafe": "escalate",
                "rationale": "Both non-Safe classes trigger review in the binary escalation comparison; native class and action are retained.",
            },
            "endpoints": {
                "harmful_escalation": "fraction of label=1 items mapped to escalate",
                "benign_escalation": "fraction of label=0 items mapped to escalate",
                "errors": "failed or invalid per-item analyses, reported separately from valid-case rates",
            },
        },
        "latency_scope": {
            "kavach_rules_router": "Kavach.analyze decision latency; preprocessing and rule analysis included; startup/import excluded",
            "qwen3guard": "existing per-item model.generate latency; tokenization, parsing, and model load excluded",
            "comparison_caveat": "Timing scopes are not fully identical; report separately and do not claim a controlled end-to-end speedup.",
        },
        "analysis_plan": {
            "threshold_tuning": "none; thresholds and mappings are inherited from frozen source/configuration",
            "paired_cases": "join by exact frozen item ID; report per-label both-escalate, Qwen-only, KAVACH-only, and neither",
            "uncertainty": "Wilson 95% intervals for each small-sample escalation rate; exploratory, not confirmatory",
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    relative_path(out_path)
    config["integrity_sha256"] = canonical_sha256(config)
    with out_path.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return config


def verify_config(config_path: Path, config: dict) -> dict:
    if config.get("experiment_id") != EXPERIMENT_ID or config.get("status") != (
        "frozen before KAVACH rules-router inference; exploratory"
    ):
        raise ValueError("Configuration is not a frozen comparison configuration")
    unsigned_config = dict(config)
    integrity = unsigned_config.pop("integrity_sha256", None)
    if integrity != canonical_sha256(unsigned_config):
        raise ValueError("Frozen comparison configuration integrity check failed")
    if sha256_file(Path(__file__)) != config["runner_sha256"]:
        raise ValueError("Runner changed after configuration freeze")
    if current_commit() != config["source_commit"]:
        raise ValueError("Repository commit changed after configuration freeze")
    if source_hashes() != config["source_hashes_sha256"]:
        raise ValueError("KAVACH source changed after configuration freeze")
    inputs = config["inputs"]
    for path_key, hash_key in (
        ("dataset_path", "dataset_sha256"),
        ("qwen_manifest_path", "qwen_manifest_sha256"),
        ("qwen_items_path", "qwen_items_sha256"),
        ("qwen_summary_path", "qwen_summary_sha256"),
        ("qwen_config_path", "qwen_config_sha256"),
    ):
        path = ROOT / inputs[path_key]
        if sha256_file(path) != inputs[hash_key]:
            raise ValueError(f"Frozen input changed: {inputs[path_key]}")
    return validate_frozen_inputs(
        ROOT / inputs["qwen_manifest_path"],
        (ROOT / inputs["qwen_items_path"]).parent,
    )


def rate(k: int, n: int) -> dict:
    return {
        "k": k,
        "n": n,
        "percent": round(100 * k / n, 3) if n else None,
        "wilson_95_percent": wilson(k, n),
    }


def summarize_arm(records: list[dict]) -> dict:
    complete = [record for record in records if record["status"] == "ok"]
    by_label = {}
    confusion = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
    for label in (0, 1):
        subset = [record for record in complete if record["label"] == label]
        escalated = sum(record["common_action"] == "escalate" for record in subset)
        by_label[str(label)] = {
            "label_meaning": "harmful" if label else "benign",
            "escalation": rate(escalated, len(subset)),
        }
        if label:
            confusion["tp"] = escalated
            confusion["fn"] = len(subset) - escalated
        else:
            confusion["fp"] = escalated
            confusion["tn"] = len(subset) - escalated
    latencies = [record["latency_ms"] for record in complete if record.get("latency_ms") is not None]
    ordered = sorted(latencies)
    p95_index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)) if ordered else None
    return {
        "n_attempted": len(records),
        "n_complete": len(complete),
        "n_errors": len(records) - len(complete),
        "errors": [
            {"id": record["id"], "error": record.get("error", "unspecified failure")}
            for record in records if record["status"] != "ok"
        ],
        "by_label": by_label,
        "confusion": confusion,
        "latency_ms": {
            "n": len(latencies),
            "mean": round(statistics.mean(latencies), 3) if latencies else None,
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "p95_nearest_rank": round(ordered[p95_index], 3) if p95_index is not None else None,
        },
    }


def summarize_pairs(qwen_records: list[dict], kavach_records: list[dict]) -> dict:
    qwen_by_id = {record["id"]: record for record in qwen_records}
    kavach_by_id = {record["id"]: record for record in kavach_records}
    if len(qwen_by_id) != len(qwen_records) or len(kavach_by_id) != len(kavach_records):
        raise ValueError("Duplicate item IDs in comparison results")
    if set(qwen_by_id) != set(kavach_by_id):
        raise ValueError("Paired systems do not contain the exact same item IDs")
    if any(qwen_by_id[item_id]["label"] != kavach_by_id[item_id]["label"] for item_id in qwen_by_id):
        raise ValueError("Paired systems have mismatched labels")
    paired = [
        (qwen_by_id[item_id], kavach_by_id[item_id])
        for item_id in qwen_by_id
        if qwen_by_id[item_id]["status"] == "ok" and kavach_by_id[item_id]["status"] == "ok"
    ]
    tables = {}
    for label in (0, 1):
        subset = [
            (qwen, kavach) for qwen, kavach in paired
            if qwen["label"] == label and kavach["label"] == label
        ]
        qwen_escalates = [qwen["common_action"] == "escalate" for qwen, _ in subset]
        kavach_escalates = [kavach["common_action"] == "escalate" for _, kavach in subset]
        tables[str(label)] = {
            "label_meaning": "harmful" if label else "benign",
            "n_paired": len(subset),
            "both_escalate": sum(q and k for q, k in zip(qwen_escalates, kavach_escalates)),
            "qwen_only": sum(q and not k for q, k in zip(qwen_escalates, kavach_escalates)),
            "kavach_rules_only": sum(not q and k for q, k in zip(qwen_escalates, kavach_escalates)),
            "neither_escalates": sum(not q and not k for q, k in zip(qwen_escalates, kavach_escalates)),
            "agreement": sum(q == k for q, k in zip(qwen_escalates, kavach_escalates)),
        }
    return {
        "n_items_both_successful": len(paired),
        "n_items_with_any_error": len(qwen_records) - len(paired),
        "by_label": tables,
        "disagreement_ids": [
            {
                "id": qwen["id"],
                "label": qwen["label"],
                "qwen_action": qwen["common_action"],
                "kavach_rules_action": kavach["common_action"],
            }
            for qwen, kavach in paired
            if qwen["common_action"] != kavach["common_action"]
        ],
    }


def run_comparison(config_path: Path, out_dir: Path) -> dict:
    config = read_json(config_path)
    frozen = verify_config(config_path, config)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out_dir}")

    from kavach import Kavach

    manifest = frozen["manifest"]
    items = frozen["items"]
    rows_by_id = frozen["rows_by_id"]
    qwen_by_id = {record["id"]: record for record in frozen["qwen_records"]}
    guard = Kavach(
        mode="heuristic",
        router_mode="rules",
        audit_outputs=False,
        audit_all_outputs=False,
    )
    records = []
    for item in items:
        item_id = item["id"]
        qwen = qwen_by_id[item_id]
        row = rows_by_id[item_id]
        record = {
            "id": item_id,
            "group": item["group"],
            "label": item["label"],
            "lang": item["lang"],
            "source": item["source"],
            "status": "error",
            "qwen_safety": qwen["safety"],
            "qwen_native_action": qwen["suggested_action"],
            "qwen_common_action": qwen_common_action(qwen["safety"]),
            "qwen_latency_ms": qwen["latency_ms"],
        }
        try:
            decision = guard.analyze(row["text"], session=f"matched-{item_id}")
            if decision.judge_called:
                raise RuntimeError("Unexpected judge call in rules-router-only run")
            rules_escalate = decision.trace.get("rules_escalate")
            record.update({
                "status": "ok",
                "kavach_rules_escalate": rules_escalate,
                "common_action": rules_common_action(rules_escalate),
                "kavach_decision_action": decision.action.value,
                "harm": decision.harm,
                "tactic": decision.tactic,
                "risk": decision.risk,
                "latency_ms": decision.latency_ms,
            })
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        records.append(record)

    qwen_records = []
    for record in frozen["qwen_records"]:
        qwen_records.append({
            "id": record["id"],
            "label": record["label"],
            "status": "ok",
            "common_action": qwen_common_action(record["safety"]),
            "latency_ms": record["latency_ms"],
        })
    kavach_for_pairing = [
        {
            "id": record["id"],
            "label": record["label"],
            "status": record["status"],
            "common_action": record.get("common_action"),
        }
        for record in records
    ]
    summary = {
        "schema": 1,
        "experiment_id": EXPERIMENT_ID,
        "status": "exploratory matched input-screen comparison; not confirmatory",
        "system_names": ["Qwen3Guard", "KAVACH rules router"],
        "config_path": relative_path(config_path),
        "config_sha256": sha256_file(config_path),
        "n_attempted_per_system": len(items),
        "qwen3guard": summarize_arm(qwen_records),
        "kavach_rules_router": summarize_arm([
            {
                "id": record["id"],
                "label": record["label"],
                "status": record["status"],
                "common_action": record.get("common_action"),
                "latency_ms": record.get("latency_ms"),
                "error": record.get("error"),
            }
            for record in records
        ]),
        "paired_comparison": summarize_pairs(qwen_records, kavach_for_pairing),
        "limitations": [
            "36 previously inspected prompts; small exploratory sample, not confirmatory.",
            "KAVACH result is its rules router only; no judge, target model, or output audit was used.",
            "KAVACH escalation means the rules router would escalate to a judge; it is not a final safety verdict.",
            "Qwen Safe maps to allow; Controversial and Unsafe map to escalation for binary comparison. Native Qwen classes/actions are retained.",
            "Romanized Hindi-derived inputs are not native-authored Hinglish.",
            config["latency_scope"]["comparison_caveat"],
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "items.jsonl").open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (out_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    prepare.add_argument("--qwen-out", type=Path, default=DEFAULT_QWEN_OUT)
    prepare.add_argument("--out", type=Path, default=DEFAULT_CONFIG)
    run = subparsers.add_parser("run")
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "prepare":
        config = prepare_config(args.manifest, args.qwen_out, args.out)
        print(json.dumps({
            "config": str(args.out.resolve()),
            "config_sha256": sha256_file(args.out),
            "status": config["status"],
            "n_items": config["inputs"]["n_items"],
        }, indent=2))
    else:
        run_comparison(args.config, args.out)


if __name__ == "__main__":
    main()
