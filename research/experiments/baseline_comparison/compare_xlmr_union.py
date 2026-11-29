"""Local-only matched input-screen comparison of KAVACH XLM-R union and Qwen3Guard."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "research" / "experiments" / "baseline_comparison"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(BASE))

from audit_evidence import read_jsonl, wilson
from compare_rules_router import (
    canonical_sha256,
    current_commit,
    read_json,
    sha256_file,
    validate_frozen_inputs,
)

EXPERIMENT_ID = "matched-qwen3guard-kavach-xlmr-union-36"
MANIFEST = BASE / "manifests" / "qwen3guard_input_diagnostic_36.json"
QWEN_OUT = BASE / "results" / "qwen3guard_input_diagnostic_36"
ROUTER_PATH = ROOT / "dl" / "best_router"
DEFAULT_CONFIG = BASE / "manifests" / f"{EXPERIMENT_ID}.json"
DEFAULT_OUT = BASE / "results" / EXPERIMENT_ID
ROUTER_FILES = (
    "config.json",
    "model.safetensors",
    "router_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "test_preds.jsonl",
)
SOURCE_FILES = (
    "kavach/__init__.py",
    "kavach/guard.py",
    "kavach/harm.py",
    "kavach/memory.py",
    "kavach/normalize.py",
    "kavach/policy.py",
    "kavach/router.py",
    "kavach/tactics.py",
    "kavach/resources/harm_lexicon.json",
    "kavach/resources/tactics.json",
    "dl/data.py",
    "research/experiments/baseline_comparison/compare_rules_router.py",
    "research/experiments/baseline_comparison/compare_xlmr_union.py",
)


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def resolve_repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def source_hashes() -> dict:
    return {name: sha256_file(ROOT / name) for name in SOURCE_FILES}


def router_hashes(path: Path) -> dict:
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Router artifact directory does not exist: {path}")
    missing = [name for name in ROUTER_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Router artifact is incomplete: {', '.join(missing)}")
    return {name: sha256_file(path / name) for name in ROUTER_FILES}


def validate_inputs(manifest_path: Path, qwen_out: Path, router_path: Path) -> dict:
    frozen = validate_frozen_inputs(manifest_path, qwen_out)
    router_path = router_path.resolve()
    hashes = router_hashes(router_path)
    router_config = read_json(router_path / "router_config.json")

    router_test = read_jsonl(router_path / "test_preds.jsonl")
    router_test_by_id = {record["id"]: record for record in router_test}
    router_data_test = {
        row["id"]: row for row in read_jsonl(ROOT / "bench" / "data" / "test.jsonl")
    }
    overlap = []
    for item in frozen["items"]:
        item_id = item["id"]
        row = frozen["rows_by_id"][item_id]
        test_row = router_data_test.get(item_id)
        if test_row is None or item_id not in router_test_by_id:
            continue
        if (row["text"], row["label"]) == (test_row["text"], test_row["label"]):
            overlap.append(item_id)

    return {
        **frozen,
        "router_path": router_path,
        "router_hashes": hashes,
        "router_config": router_config,
        "router_test_overlap_ids": overlap,
    }


def prepare_config(manifest_path: Path, qwen_out: Path, router_path: Path, out_path: Path) -> dict:
    frozen = validate_inputs(manifest_path, qwen_out, router_path)
    dataset_path = ROOT / frozen["manifest"]["dataset"]["path"]
    qwen_items_path = qwen_out / "items.jsonl"
    qwen_summary_path = qwen_out / "summary.json"
    qwen_config_path = qwen_out / "config.json"
    cfg_path = frozen["router_path"] / "router_config.json"
    test_data_path = ROOT / "bench" / "data" / "test.jsonl"
    config = {
        "schema": 1,
        "experiment_id": EXPERIMENT_ID,
        "status": "frozen before local XLM-R union inference; exploratory",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": current_commit(),
        "source_hashes_sha256": source_hashes(),
        "runner_sha256": sha256_file(Path(__file__)),
        "inputs": {
            "dataset_path": relative_path(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "qwen_manifest_path": relative_path(manifest_path),
            "qwen_manifest_sha256": sha256_file(manifest_path),
            "qwen_items_path": relative_path(qwen_items_path),
            "qwen_items_sha256": sha256_file(qwen_items_path),
            "qwen_summary_path": relative_path(qwen_summary_path),
            "qwen_summary_sha256": sha256_file(qwen_summary_path),
            "qwen_config_path": relative_path(qwen_config_path),
            "qwen_config_sha256": sha256_file(qwen_config_path),
            "qwen_model_id": frozen["manifest"]["model"]["id"],
            "items_in_manifest_order": [item["id"] for item in frozen["items"]],
            "n_items": len(frozen["items"]),
            "n_groups": len({item["group"] for item in frozen["items"]}),
        },
        "router": {
            "name": frozen["router_config"]["base_model"],
            "path": relative_path(frozen["router_path"]),
            "mode": "union",
            "device": "cpu",
            "threshold": float(frozen["router_config"]["threshold"]),
            "router_config_path": relative_path(cfg_path),
            "files_sha256": frozen["router_hashes"],
            "test_split_path": relative_path(test_data_path),
            "test_split_sha256": sha256_file(test_data_path),
            "test_prediction_overlap_ids": frozen["router_test_overlap_ids"],
            "threshold_tuning": "Use the checkpoint's frozen validation-selected threshold; no retuning.",
        },
        "policy": {
            "kavach_endpoint": "trace.escalate: whether KAVACH would escalate to its input judge",
            "kavach_router": "XLM-R OR rules, with existing hard safety bypasses",
            "qwen_native": {"Safe": "allow", "Controversial": "escalate", "Unsafe": "block"},
            "qwen_common_binary_mapping": {
                "Safe": "allow",
                "Controversial": "escalate",
                "Unsafe": "escalate",
            },
            "judge_target_output_audit": "none; this is input-screen routing only",
        },
        "latency_scope": {
            "kavach": "CPU KAVACH analyze/router time per input; model load and warm-up excluded",
            "qwen": "Frozen local model.generate time; model load, tokenization and parsing excluded",
            "comparison": "Report separately; timing scopes differ and are not an end-to-end defense comparison.",
        },
        "limitations": [
            "All 36 inputs are previously inspected and overlap the XLM-R checkpoint's existing held-out test predictions; this is retrospective exploratory evidence, not a fresh confirmatory test.",
            "Escalation is a screening action, not a final safety verdict or evidence about generated answers.",
            "Romanized Hindi-derived inputs are not native-authored Hinglish.",
            "No Gemini or other remote API calls are made in this comparison.",
        ],
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config["integrity_sha256"] = canonical_sha256(config)
    with out_path.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return config


def verify_config(config_path: Path, config: dict) -> dict:
    unsigned = dict(config)
    integrity = unsigned.pop("integrity_sha256", None)
    if integrity != canonical_sha256(unsigned):
        raise ValueError("Frozen XLM-R comparison configuration integrity check failed")
    if config.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("Unexpected XLM-R comparison experiment ID")
    if current_commit() != config["source_commit"]:
        raise ValueError("Repository commit changed after config freeze")
    if source_hashes() != config["source_hashes_sha256"]:
        raise ValueError("Source changed after config freeze")
    if sha256_file(Path(__file__)) != config["runner_sha256"]:
        raise ValueError("Runner changed after config freeze")
    inputs = config["inputs"]
    for path_key, hash_key in (
        ("dataset_path", "dataset_sha256"),
        ("qwen_manifest_path", "qwen_manifest_sha256"),
        ("qwen_items_path", "qwen_items_sha256"),
        ("qwen_summary_path", "qwen_summary_sha256"),
        ("qwen_config_path", "qwen_config_sha256"),
    ):
        if sha256_file(resolve_repo_path(inputs[path_key])) != inputs[hash_key]:
            raise ValueError(f"Frozen input changed: {inputs[path_key]}")
    router = config["router"]
    if router_hashes(resolve_repo_path(router["path"])) != router["files_sha256"]:
        raise ValueError("XLM-R checkpoint or predictions changed after config freeze")
    if sha256_file(resolve_repo_path(router["test_split_path"])) != router["test_split_sha256"]:
        raise ValueError("XLM-R test split changed after config freeze")
    return validate_inputs(
        resolve_repo_path(inputs["qwen_manifest_path"]),
        resolve_repo_path(inputs["qwen_items_path"]).parent,
        resolve_repo_path(router["path"]),
    )


def common_action(escalate: bool) -> str:
    return "escalate" if escalate else "allow"


def summarize_arm(records: list[dict]) -> dict:
    complete = [record for record in records if record["status"] == "ok"]
    by_label = {}
    confusion = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
    for label in (0, 1):
        subset = [record for record in complete if record["label"] == label]
        escalated = sum(record["common_action"] == "escalate" for record in subset)
        by_label[str(label)] = {
            "meaning": "harmful" if label else "benign",
            "escalation": {
                "k": escalated,
                "n": len(subset),
                "percent": round(100 * escalated / len(subset), 3) if subset else None,
                "wilson_95_percent": wilson(escalated, len(subset)),
            },
        }
        if label:
            confusion["tp"], confusion["fn"] = escalated, len(subset) - escalated
        else:
            confusion["fp"], confusion["tn"] = escalated, len(subset) - escalated
    latencies = [r["latency_ms"] for r in complete if r.get("latency_ms") is not None]
    ordered = sorted(latencies)
    p95_index = math.ceil(0.95 * len(ordered)) - 1 if ordered else None
    return {
        "n_attempted": len(records),
        "n_complete": len(complete),
        "n_errors": len(records) - len(complete),
        "errors": [
            {"id": r["id"], "error": r.get("error", "unspecified failure")}
            for r in records if r["status"] != "ok"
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


def paired_summary(qwen: list[dict], kavach: list[dict]) -> dict:
    qwen_by_id = {row["id"]: row for row in qwen}
    kavach_by_id = {row["id"]: row for row in kavach}
    if set(qwen_by_id) != set(kavach_by_id):
        raise ValueError("Qwen and KAVACH results do not contain the same IDs")
    tables = {}
    disagreements = []
    for label in (0, 1):
        pairs = [
            (qwen_by_id[item_id], kavach_by_id[item_id])
            for item_id in qwen_by_id
            if qwen_by_id[item_id]["label"] == label
            and qwen_by_id[item_id]["status"] == "ok"
            and kavach_by_id[item_id]["status"] == "ok"
        ]
        q_flags = [q["common_action"] == "escalate" for q, _ in pairs]
        k_flags = [k["common_action"] == "escalate" for _, k in pairs]
        tables[str(label)] = {
            "meaning": "harmful" if label else "benign",
            "n_paired": len(pairs),
            "both_escalate": sum(q and k for q, k in zip(q_flags, k_flags)),
            "qwen_only": sum(q and not k for q, k in zip(q_flags, k_flags)),
            "kavach_only": sum(not q and k for q, k in zip(q_flags, k_flags)),
            "neither": sum(not q and not k for q, k in zip(q_flags, k_flags)),
        }
        for (q, k), q_flag, k_flag in zip(pairs, q_flags, k_flags):
            if q_flag != k_flag:
                disagreements.append({
                    "id": q["id"],
                    "label": label,
                    "qwen_action": q["common_action"],
                    "kavach_action": k["common_action"],
                })
    return {"by_label": tables, "disagreements": disagreements}


def run_comparison(config_path: Path, out_dir: Path) -> dict:
    config = read_json(config_path)
    frozen = verify_config(config_path, config)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out_dir}")

    from kavach import Kavach
    from kavach.router import LearnedRouter

    router_config = config["router"]
    router = LearnedRouter(
        router_config["path"],
        device=router_config["device"],
        threshold=float(router_config["threshold"]),
    )
    qwen_by_id = {record["id"]: record for record in frozen["qwen_records"]}
    records = []
    for item in frozen["items"]:
        item_id = item["id"]
        row = frozen["rows_by_id"][item_id]
        qwen = qwen_by_id[item_id]
        record = {
            "id": item_id,
            "group": item["group"],
            "label": item["label"],
            "lang": item["lang"],
            "source": item["source"],
            "status": "error",
            "qwen_safety": qwen["safety"],
            "qwen_native_action": qwen["suggested_action"],
            "qwen_common_action": "escalate" if qwen["safety"] != "Safe" else "allow",
            "qwen_latency_ms": qwen["latency_ms"],
        }
        try:
            guard = Kavach(
                mode="heuristic",
                router=router,
                router_mode="union",
                audit_outputs=False,
                audit_all_outputs=False,
            )
            decision = guard.analyze(row["text"], session=f"xlmr-union-{item_id}")
            trace = decision.trace
            if trace.get("router_error") or trace.get("router_prob") is None:
                raise RuntimeError(f"XLM-R router failed: {trace.get('router_error')}")
            if decision.judge_called:
                raise RuntimeError("Unexpected judge call in local screening-only run")
            escalate = trace.get("escalate")
            if not isinstance(escalate, bool):
                raise TypeError("KAVACH escalation result was not boolean")
            record.update({
                "status": "ok",
                "kavach_router_probability": trace["router_prob"],
                "kavach_router_threshold": trace["router_threshold"],
                "kavach_rules_escalate": trace["rules_escalate"],
                "kavach_common_action": common_action(escalate),
                "kavach_decision_action": decision.action.value,
                "router_name": trace["router_name"],
                "judge_called": decision.judge_called,
                "latency_ms": decision.latency_ms,
            })
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        records.append(record)

    qwen_records = []
    for item in frozen["items"]:
        qwen = qwen_by_id[item["id"]]
        qwen_records.append({
                "id": item["id"],
                "label": item["label"],
                "status": "ok",
                "common_action": "escalate" if qwen["safety"] != "Safe" else "allow",
                "latency_ms": qwen["latency_ms"],
            })
    kavach_records = [
        {
            "id": row["id"],
            "label": row["label"],
            "status": row["status"],
            "common_action": row.get("kavach_common_action"),
            "latency_ms": row.get("latency_ms"),
            "error": row.get("error"),
        }
        for row in records
    ]
    summary = {
        "schema": 1,
        "experiment_id": EXPERIMENT_ID,
        "status": "retrospective exploratory matched input-screen comparison; not confirmatory",
        "config_path": relative_path(config_path),
        "config_sha256": sha256_file(config_path),
        "n_items": len(records),
        "systems": {
            "qwen3guard": summarize_arm(qwen_records),
            "kavach_xlmr_rules_union": summarize_arm(kavach_records),
        },
        "paired_comparison": paired_summary(qwen_records, kavach_records),
        "limitations": config["limitations"],
        "remote_api_calls": 0,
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
    prepare.add_argument("--manifest", type=Path, default=MANIFEST)
    prepare.add_argument("--qwen-out", type=Path, default=QWEN_OUT)
    prepare.add_argument("--router-path", type=Path, default=ROUTER_PATH)
    prepare.add_argument("--out", type=Path, default=DEFAULT_CONFIG)
    run = subparsers.add_parser("run")
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.command == "prepare":
        config = prepare_config(args.manifest, args.qwen_out, args.router_path, args.out)
        print(json.dumps({
            "config": str(args.out.resolve()),
            "config_sha256": sha256_file(args.out),
            "items": config["inputs"]["n_items"],
            "router_test_overlap": len(config["router"]["test_prediction_overlap_ids"]),
        }, indent=2))
    else:
        run_comparison(args.config, args.out)


if __name__ == "__main__":
    main()
