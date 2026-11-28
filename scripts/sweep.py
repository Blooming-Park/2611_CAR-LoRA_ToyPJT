"""Compression-strength sweep: evaluation only, on adapters saved by run.py.

For each saved adapter (arm x seed) and the bare base model (zero_shot), measure
CSQA accuracy while one compression knob gets stronger:
    bits          16 (BF16) -> 8 -> ... -> 2      (INT-b fake-quant, group 64)
    prune_ratios  0 -> 30 % of MLP channels removed  (nested masks)
    skip_layers   0 -> 6 decoder layers skipped      (nested, averaged over orders)

Usage:
    python scripts/sweep.py --source results/full
    python scripts/sweep.py --source /workspace/full_results --run-name sweep_full
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from peft import get_peft_model_state_dict, set_peft_model_state_dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from carlora.data import letter_token_ids, load_csqa  # noqa: E402
from carlora.engine import build_model, evaluate, load_tokenizer  # noqa: E402


def points(sw: dict, n_layers: int):
    """Yield (axis, strength, op, setup) where setup(cm) configures the manager."""
    for b in sw["bits"]:
        op = "bf16" if b >= 16 else f"int{b}"
        yield "bits", b, op, None
    for r in sw["prune_ratios"]:
        yield "prune_ratios", r, ("sp" if r > 0 else "bf16"), r
    middle = list(range(1, n_layers - 1))
    orders = []
    for o in range(sw["skip_orders"]):
        perm = middle[:]
        random.Random(1000 + o).shuffle(perm)
        orders.append(perm)
    for k in sw["skip_layers"]:
        if k == 0:
            yield "skip_layers", 0, "bf16", None
            continue
        for o, perm in enumerate(orders):
            yield "skip_layers", k, "ls", ("order", o, sorted(perm[:k]))


def configure(cm, axis, setup, base_prune):
    cm.fixed_skip = None
    if cm.prune_ratio != base_prune:
        cm.set_prune_ratio(base_prune)
    if axis == "prune_ratios" and setup is not None:
        cm.set_prune_ratio(setup)
    if axis == "skip_layers" and setup is not None:
        cm.fixed_skip = setup[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="finished run dir with meta.json and adapters/")
    ap.add_argument("--config", default=str(ROOT / "configs" / "sweep.yaml"))
    ap.add_argument("--run-name", help="override results/<run_name>")
    ap.add_argument("--model", help="override model id (smoke test)")
    ap.add_argument("--dataset", help="override dataset (smoke test)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override sweep.yaml values")
    args = ap.parse_args()

    src = Path(args.source)
    sw = yaml.safe_load(Path(args.config).read_text())
    for kv in args.set:
        k, v = kv.split("=", 1)
        sw[k] = yaml.safe_load(v)
    if args.run_name:
        sw["run_name"] = args.run_name
    cfg = json.loads((src / "meta.json").read_text())["config"]
    if args.model:
        cfg["model"] = args.model
    if args.dataset:
        cfg["dataset"] = args.dataset

    adapters = {}
    for f in sorted((src / "adapters").glob("*_s*.pt")):
        arm, seed = f.stem.rsplit("_s", 1)
        if arm in sw["arms"]:
            adapters[(arm, int(seed))] = f
    if not adapters:
        raise SystemExit(f"no adapters for {sw['arms']} in {src / 'adapters'}")

    out = ROOT / "results" / sw["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tok = load_tokenizer(cfg["model"])
    letter_token_ids(tok)
    _, eval_rows = load_csqa(0.0, cfg["eval_fraction"], cfg["dataset"])
    model, cm, device = build_model(cfg, seed=0)
    model.eval()
    base_prune = cm.prune_ratio
    pts = list(points(sw, len(cm.layers)))
    jobs = ([("zero_shot", 0, None)] if "zero_shot" in sw["arms"] else []) + \
           [(a, s, f) for (a, s), f in sorted(adapters.items(), key=lambda x: (sw["arms"].index(x[0][0]), x[0][1]))]
    print(f"[sweep] {len(jobs)} adapters x {len(pts)} points, eval n={len(eval_rows)}", flush=True)

    rows = []
    for arm, seed, path in jobs:
        if path is not None:
            st = torch.load(path, map_location="cpu")
            set_peft_model_state_dict(model, st)
            now = get_peft_model_state_dict(model)
            bad = [k for k in st if not torch.allclose(now[k].float().cpu(), st[k].float())]
            if bad:
                raise RuntimeError(f"adapter {path.name} did not load: {bad[:3]}")
        t0 = time.time()
        for axis, strength, op, setup in pts:
            configure(cm, axis, setup, base_prune)
            r = evaluate(model, cm, tok, eval_rows, op, cfg, device, use_adapter=path is not None)
            rows.append({"arm": arm, "seed": seed, "axis": axis, "strength": strength,
                         "order": setup[1] if axis == "skip_layers" and setup else 0,
                         "op": op, "acc": r["acc"], "nll": r["nll"]})
        configure(cm, "bits", None, base_prune)
        print(f"[sweep] {arm:20s} seed={seed} done in {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "sweep.csv", index=False)
    meta = {"source": str(src), "sweep": sw, "train_config": cfg, "n_eval": len(eval_rows),
            "total_seconds": time.time() - t_start,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (out / "sweep_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[done] {meta['total_seconds']:.0f}s -> {out}", flush=True)

    import sweep_report
    sweep_report.write_report(out)


if __name__ == "__main__":
    main()
