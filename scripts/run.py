"""Run every arm (train + evaluation matrix) for one config, then write a report.

Usage:
    python scripts/run.py --config configs/preflight.yaml
    python scripts/run.py --config configs/full.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from carlora.compress import QUANT_OPS  # noqa: E402
from carlora.data import letter_token_ids, load_csqa  # noqa: E402
from carlora.engine import (build_model, delta_w_distance, evaluate, load_tokenizer,  # noqa: E402
                            lora_state, train_arm)


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if "inherit" in cfg:
        parent = load_config(path.parent / cfg.pop("inherit"))
        parent.update(cfg)
        cfg = parent
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", help="override model id (e.g. a tiny model for a CPU smoke test)")
    ap.add_argument("--dataset", help="override dataset (HF id or local dir with train/validation.jsonl)")
    ap.add_argument("--run-name", help="override results/<run_name>")
    ap.add_argument("--arms", help="comma-separated subset of arm names")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override scalar config values, e.g. --set inner_steps=5 train_fraction=1.0")
    ap.add_argument("--epochs-scale", type=float, default=1.0, help="multiply all epochs (smoke tests)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if args.model:
        cfg["model"] = args.model
    if args.dataset:
        cfg["dataset"] = args.dataset
    if args.run_name:
        cfg["run_name"] = args.run_name
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    arms = cfg["arms"]
    if args.arms:
        keep = set(args.arms.split(","))
        arms = [a for a in arms if a["name"] in keep]
    for a in arms:
        e = cfg["base_epochs"] if a["epochs"] == "base" else cfg["car_epochs"] if a["epochs"] == "car" else a["epochs"]
        a["epochs"] = max(1, int(round(e * args.epochs_scale)))

    out = ROOT / "results" / cfg["run_name"]
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tok = load_tokenizer(cfg["model"])
    letter_token_ids(tok)  # fails early if letters are not single distinct tokens
    train_rows, eval_rows = load_csqa(cfg["train_fraction"], cfg["eval_fraction"], cfg["dataset"])
    print(f"[data] train={len(train_rows)} eval={len(eval_rows)}", flush=True)

    meta = {"config": cfg, "arms": arms, "n_train": len(train_rows), "n_eval": len(eval_rows),
            "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    metrics, train_log, runs, eps_rows = [], [], [], []

    # ---- zero-shot rows + compression sanity (relative weight error) ----
    model, cm, device = build_model(cfg, seed=0)
    meta["quant_rel_error"] = {op: cm.relative_error(op) for op in cfg["eval_ops"] if op in QUANT_OPS}
    for op in cfg["eval_ops"]:
        t0 = time.time()
        r = evaluate(model, cm, tok, eval_rows, op, cfg, device, use_adapter=False)
        metrics.append({"arm": "zero_shot", "seed": 0, "eval_op": op, **r, "eval_seconds": time.time() - t0})
        print(f"[zero_shot] {op:5s} acc={r['acc']:.2f}", flush=True)
    del model, cm
    _free()

    # ---- arms ----
    states = {}
    for seed in cfg["seeds"]:
        for arm in arms:
            print(f"[train] {arm['name']} seed={seed} ops={arm['train_ops']} epochs={arm['epochs']}", flush=True)
            model, cm, device = build_model(cfg, seed=seed)
            info = train_arm(model, cm, tok, train_rows, arm, cfg, seed, device, log=train_log)
            runs.append({"arm": arm["name"], "seed": seed, **{k: v for k, v in info.items() if k != "outer_samples"},
                         "outer_samples": json.dumps(info["outer_samples"])})
            print(f"[train] done in {info['train_seconds']:.0f}s, outer samples {info['outer_samples']}", flush=True)
            for op in cfg["eval_ops"]:
                t0 = time.time()
                r = evaluate(model, cm, tok, eval_rows, op, cfg, device)
                metrics.append({"arm": arm["name"], "seed": seed, "eval_op": op, **r,
                                "eval_seconds": time.time() - t0})
                print(f"[eval] {arm['name']:20s} {op:5s} acc={r['acc']:.2f} nll={r['nll']:.3f}", flush=True)
            st = lora_state(model)
            torch.save(st, out / "adapters" / f"{arm['name']}_s{seed}.pt")
            states[(arm["name"], seed)] = st
            del model, cm
            _free()
        # eps_gen proxy (Thm. 1): distance between CAR-LoRA and each specialised oracle
        scaling = cfg["lora_alpha"] / cfg["lora_r"]
        for k in ("int8", "nf4", "fp4"):
            a, b = ("carlora", seed), (f"qlora_{k}", seed)
            if a in states and b in states:
                eps_rows.append({"seed": seed, "op": k, "eps_gen": delta_w_distance(states[a], states[b], scaling)})

    meta["total_seconds"] = time.time() - t_start
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(train_log).to_csv(out / "train_log.csv", index=False)
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(eps_rows).to_csv(out / "eps_gen.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[done] {meta['total_seconds']:.0f}s -> {out}", flush=True)

    import report
    report.write_report(out, full_cfg=load_config(ROOT / "configs" / "full.yaml"))


def _free():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
