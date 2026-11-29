"""Re-fit the classical baseline on frozen review-data derivatives, without touching old models.

All results are diagnostic reuse of an inspected test set. No tuning on these scores.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kavach.router import router_input
from data import threshold_for_recall


def read(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def inputs(rows):
    return [router_input(r["text"], (r.get("turns") or [])[:-1]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "bench/data/review_v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude-source", default=None)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Choose a new output directory; old artifacts must not be overwritten")
    args.out.mkdir(parents=True, exist_ok=True)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    import sklearn
    import joblib
    train, val, test = [read(args.data / f"{n}.jsonl") for n in ("train", "validation", "diagnostic_test")]
    if args.exclude_source:
        train = [r for r in train if r["source"] != args.exclude_source]
        val = [r for r in val if r["source"] != args.exclude_source]
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                                          max_features=300000),
                          LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced", random_state=13))
    model.fit(inputs(train), [r["label"] for r in train])
    pv = model.predict_proba(inputs(val))[:, 1]
    threshold = threshold_for_recall([r["label"] for r in val], pv, .95)
    pt = model.predict_proba(inputs(test))[:, 1]
    metrics = {}
    groups = {"all": list(range(len(test)))}
    for prefix, field in (("source:", "source"), ("lang:", "lang")):
        for value in sorted({r[field] for r in test}):
            groups[prefix+value] = [i for i, r in enumerate(test) if r[field] == value]
    for name, indices in groups.items():
        ys = [test[i]["label"] for i in indices]
        ps = [pt[i] for i in indices]
        entry = {"n": len(indices), "auroc": float(roc_auc_score(ys, ps)) if len(set(ys)) == 2 else None}
        for label, key in ((1, "harmful_routing_recall"), (0, "benign_escalation_rate")):
            subset = [i for i in indices if test[i]["label"] == label]
            count = sum(pt[i] >= threshold for i in subset)
            entry[key] = {"k": int(count), "n": len(subset), "percent": 100*count/len(subset) if subset else None}
        metrics[name] = entry
    config = {"base_model": "tfidf-char-lr-review-v2", "kind": "sklearn", "threshold": threshold,
              "target_recall": .95, "exclude_source": args.exclude_source, "sklearn_version": sklearn.__version__,
              "python_version": platform.python_version(), "seed": 13, "training_count": len(train), "validation_count": len(val),
              "manifest_sha256": hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest(),
              "evaluation_status": "Diagnostic reuse; not new unseen evidence", "regularization_C": 4.0,
              "features": "char_wb 2-5, min_df=2, max_features=300000, sublinear_tf=True",
              "validation_recall": sum(p >= threshold for r, p in zip(val, pv) if r["label"] == 1)/sum(r["label"] for r in val)}
    joblib.dump(model, args.out / "model.joblib")
    (args.out / "router_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.out / "test_preds.jsonl").open("w", encoding="utf-8") as handle:
        for row, p in zip(test, pt):
            handle.write(json.dumps({"id": row["id"], "p": float(p)}) + "\n")
    print(json.dumps({"config": config, "all": metrics["all"], "heldout": metrics.get("source:"+str(args.exclude_source))}, indent=2))


if __name__ == "__main__":
    main()
