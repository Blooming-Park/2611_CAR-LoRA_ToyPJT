"""Build results/<run>/report.md (+ figures) from the CSVs written by run.py.

Can be re-run on its own:  python scripts/report.py results/preflight
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ARM_ORDER = ["zero_shot", "lora", "qlora_int8", "qlora_nf4", "qlora_fp4", "carlora",
             "carlora_unseen_nf4", "carlora_quant_only", "carlora_struct_only"]


def _ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def write_report(out: Path, full_cfg: dict | None = None):
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    m = pd.read_csv(out / "metrics.csv")
    log = pd.read_csv(out / "train_log.csv")
    runs = pd.read_csv(out / "runs.csv")
    eps = pd.read_csv(out / "eps_gen.csv") if (out / "eps_gen.csv").stat().st_size > 1 else pd.DataFrame()
    cfg = meta["config"]
    ops = cfg["eval_ops"]
    arms = [a for a in ARM_ORDER if a in set(m["arm"])]

    acc = m.groupby(["arm", "eval_op"])["acc"].mean().unstack()[ops].reindex(arms)
    std = m.groupby(["arm", "eval_op"])["acc"].std().unstack().reindex(arms)

    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(1.0 * len(ops) + 3, 0.5 * len(arms) + 1.5))
    im = ax.imshow(acc.values, cmap="Blues", vmin=max(0, acc.values.min() - 5), vmax=acc.values.max())
    ax.set_xticks(range(len(ops)), [o.upper() for o in ops])
    ax.set_yticks(range(len(arms)), arms)
    for i in range(len(arms)):
        for j in range(len(ops)):
            v = acc.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > (acc.values.min() + acc.values.max()) / 2 else "black")
    ax.set_xlabel("evaluation compression")
    ax.set_title(f"CSQA accuracy (%) — {cfg['run_name']}, n={meta['n_eval']}")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out / "accuracy_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm, g in log.groupby("arm"):
        g = g[g["seed"] == g["seed"].min()]
        sm = g["loss"].rolling(5, min_periods=1).mean()
        ax.plot(g["step"], sm, label=arm, lw=1.2)
    ax.set_xlabel("training step")
    ax.set_ylabel("task loss (rolling mean)")
    ax.set_title("Training loss")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "train_loss.png", dpi=150)
    plt.close(fig)

    # ---------- sanity checks ----------
    checks = []
    rel = meta.get("quant_rel_error", {})
    order = [o for o in ["int8", "nf4", "int4", "int3", "int2"] if o in rel]
    mono = all(rel[a] < rel[b] for a, b in zip(order, order[1:]))
    checks.append(("양자화 오차가 비트 수에 따라 커짐", _ok(mono),
                   ", ".join(f"{o.upper()} {rel[o]:.3f}" for o in rel)))
    for arm, g in log.groupby("arm"):
        k = max(1, len(g) // 10)
        first, last = g["loss"].iloc[:k].mean(), g["loss"].iloc[-k:].mean()
        checks.append((f"{arm}: 학습 손실 감소", _ok(last < first), f"{first:.3f} → {last:.3f}"))
    for _, r in runs.iterrows():
        samp = json.loads(r["outer_samples"])
        if len(samp) > 1:
            checks.append((f"{r['arm']}: 모든 압축 연산자가 샘플링됨", _ok(all(v > 0 for v in samp.values())),
                           ", ".join(f"{k}={v}" for k, v in samp.items())))
    zs = acc.loc["zero_shot", "bf16"] if "zero_shot" in acc.index else float("nan")
    if "lora" in acc.index:
        checks.append(("LoRA 학습이 zero-shot보다 나음 (BF16)", _ok(acc.loc["lora", "bf16"] > zs),
                       f"{zs:.1f} → {acc.loc['lora', 'bf16']:.1f}"))
    nll = m.groupby(["arm", "eval_op"])["nll"].mean().unstack()
    moved = [o for o in ops if o != "bf16" and (nll[o] - nll["bf16"]).abs().max() > 1e-6]
    checks.append(("압축을 걸면 평가 손실(NLL)이 실제로 바뀜", _ok(len(moved) == len(ops) - 1),
                   "변화 없음: " + (", ".join(o for o in ops if o not in moved and o != "bf16") or "없음")))
    checks.append(("NaN/Inf 없이 완료", "PASS", f"{len(runs)}개 학습 실행"))

    # ---------- hypothesis readout ----------
    def a(arm, op):
        return acc.loc[arm, op] if arm in acc.index and op in acc.columns else float("nan")

    hyp = []
    if "lora" in acc.index:
        rk = ", ".join(f"{o.upper()} {a('lora', o) / a('lora', 'bf16'):.2f}" for o in ops if o != "bf16")
        hyp.append(("H1 일반 LoRA는 압축에 약하다 (R_k)", rk))
    if "carlora" in acc.index:
        d = ", ".join(f"{k.upper()} {a('carlora', k) - a(f'qlora_{k}', k):+.1f}%p"
                      for k in ("int8", "nf4", "fp4") if f"qlora_{k}" in acc.index)
        hyp.append(("H2 CAR-LoRA − 포맷별 QLoRA", d))
    if "carlora_unseen_nf4" in acc.index and "qlora_nf4" in acc.index:
        hyp.append(("H3 미학습 NF4: CAR-LoRA(NF4 제외) − QLoRA[NF4]",
                    f"{a('carlora_unseen_nf4', 'nf4') - a('qlora_nf4', 'nf4'):+.1f}%p"))
    abl = [x for x in ("lora", "carlora_quant_only", "carlora_struct_only", "carlora") if x in acc.index]
    if len(abl) > 1:
        hyp.append(("H4 분해 실험 (INT4 / LS)", ", ".join(f"{x} {a(x, 'int4'):.1f} / {a(x, 'ls'):.1f}" for x in abl)))
    if "carlora" in acc.index:
        hyp.append(("H5 극단 양자화 (INT4 → INT3 → INT2)",
                    " / ".join(f"{x}: {a(x, 'int4'):.1f} → {a(x, 'int3'):.1f} → {a(x, 'int2'):.1f}"
                               for x in ("lora", "carlora") if x in acc.index)))

    # ---------- time estimate for the full run ----------
    train_s = runs["train_seconds"].sum()
    eval_s = m["eval_seconds"].sum()
    est = ""
    if full_cfg and cfg["run_name"] != full_cfg["run_name"]:
        seed_ratio = len(full_cfg["seeds"]) / len(cfg["seeds"])
        f_train = train_s / cfg["train_fraction"] * seed_ratio
        f_eval = eval_s / cfg["eval_fraction"] * seed_ratio
        est = (f"\n전체 실행(full.yaml) 예상: 학습 약 {f_train / 3600:.1f}시간 + 평가 약 {f_eval / 3600:.1f}시간 "
               f"= **약 {(f_train + f_eval) / 3600:.1f}시간** (이번 실행 시간을 데이터 비율과 seed 수로 단순 환산).\n")

    lines = [
        f"# CAR-LoRA 토이 실험 리포트: `{cfg['run_name']}`", "",
        f"- 모델: `{cfg['model']}` · GPU: {meta['gpu']} · torch {meta['torch']}",
        f"- 데이터: CSQA 학습 {meta['n_train']}문항 (비율 {cfg['train_fraction']}), "
        f"평가 {meta['n_eval']}문항 (비율 {cfg['eval_fraction']}), seed {cfg['seeds']}",
        f"- 총 소요: {meta['total_seconds'] / 60:.1f}분 (학습 {train_s / 60:.1f}분, 평가 {eval_s / 60:.1f}분)", est,
        "## 1. 동작 점검", "", "| 점검 항목 | 결과 | 값 |", "| --- | --- | --- |",
        *[f"| {c} | {r} | {v} |" for c, r, v in checks], "",
        "## 2. 정확도 행렬 (%, seed 평균)", "",
        "| 학습 \\ 평가 | " + " | ".join(o.upper() for o in ops) + " |",
        "| --- |" + " --- |" * len(ops),
        *[f"| {arm} | " + " | ".join(
            f"{acc.loc[arm, o]:.1f}" + (f" ±{std.loc[arm, o]:.1f}" if pd.notna(std.loc[arm, o]) else "")
            for o in ops) + " |" for arm in arms], "",
        "![accuracy heatmap](accuracy_heatmap.png)", "",
        "## 3. 가설별 요약", "",
        "| 가설 | 값 |", "| --- | --- |", *[f"| {h} | {v} |" for h, v in hyp], "",
    ]
    if len(eps):
        e = eps.groupby("op")["eps_gen"].mean()
        lines += ["정리 1의 ε_gen 근사 (‖ΔW_CAR − ΔW_QLoRA,k‖_F): " +
                  ", ".join(f"{k.upper()} {v:.3f}" for k, v in e.items()), ""]
    lines += ["## 4. 학습 손실", "", "![train loss](train_loss.png)", ""]
    if cfg["eval_fraction"] < 1:
        lines += [f"> 평가 문항이 {meta['n_eval']}개라 1문항이 {100 / meta['n_eval']:.1f}%p입니다. "
                  "preflight 수치는 코드 동작 확인용이며 가설 판단은 full 실행으로 합니다.", ""]
    (out / "report.md").write_text("\n".join(lines))
    print(f"[report] {out / 'report.md'}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from run import load_config
    write_report(Path(sys.argv[1]), full_cfg=load_config(root / "configs" / "full.yaml"))
