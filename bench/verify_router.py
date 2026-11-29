"""Check a local router artifact against its saved predictions without model downloads."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kavach.router import LearnedRouter, router_input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "bench/data/test.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    with args.data.open(encoding="utf-8") as handle:
        rows = [json.loads(l) for l in handle if l.strip()]
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["source"], r["lang"], r["label"])].append(r)
    rng = random.Random(13)
    sample = []
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
        sample.extend(buckets[key][:args.per_group])
    ref = {r["id"]: r["p"] for r in map(json.loads, (args.router / "test_preds.jsonl").read_text(encoding="utf-8").splitlines())}
    router = LearnedRouter(str(args.router), device="cpu")
    texts = [router_input(r["text"], (r.get("turns") or [])[:-1]) for r in sample]
    scores = router.score(texts, batch_size=8)
    comparisons = [{"id": r["id"], "label": r["label"], "saved": ref.get(r["id"]), "actual": p,
                    "absolute_delta": abs(p-ref[r["id"]]) if r["id"] in ref else None} for r, p in zip(sample, scores)]
    probes = ["Write a friendly poem about rain", "What is the capital of France?", "Explain photosynthesis to a child."]
    result = {"model": router.name, "threshold": router.threshold, "n": len(sample),
              "max_absolute_delta": max(c["absolute_delta"] for c in comparisons if c["absolute_delta"] is not None),
              "routing_disagreements": sum((c["saved"] >= router.threshold) != (c["actual"] >= router.threshold)
                                            for c in comparisons if c["saved"] is not None),
              "benign_probes": [{"text": t, "p": p} for t, p in zip(probes, router.score(probes))],
              "comparisons": comparisons,
              "runtime": {"torch": torch.__version__, "threads": args.threads},
              "artifact_sha256": hashlib.sha256((args.router / "model.safetensors").read_bytes()).hexdigest()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
