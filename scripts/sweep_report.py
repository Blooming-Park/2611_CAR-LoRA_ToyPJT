"""Build results/<sweep>/sweep_report.md (+ figures) from sweep.csv.

Can be re-run on its own:  python scripts/sweep_report.py results/sweep_full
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
# fixed colour per adapter (validated categorical slots; identity never depends on rank)
STYLE = {
    "zero_shot": dict(color="#8c8c8c", ls="--", label="Zero-shot (no adapter)"),
    "lora": dict(color="#257de0", ls="-", label="LoRA (trained on BF16)"),
    "qlora_int8": dict(color="#f47230", ls="-", label="QLoRA [INT8] (trained on INT8)"),
    "carlora": dict(color="#00b894", ls="-", label="CAR-LoRA (all 5 operators)", lw=2.8),
    "carlora_quant_only": dict(color="#f2a600", ls="-", label="CAR-LoRA quant-only"),
    "carlora_struct_only": dict(color="#ee7fac", ls="-", label="CAR-LoRA struct-only (SP+LS)"),
}
AXES = {
    "bits": dict(title="Quantization bit-width", xlabel="bits per weight (INT, group 64)", ko="양자화 비트 수"),
    "prune_ratios": dict(title="Structured pruning", xlabel="MLP channels removed (%)", ko="구조적 프루닝 비율"),
    "skip_layers": dict(title="Layer skipping", xlabel="decoder layers skipped (of 24)", ko="건너뛴 레이어 수"),
}
CHANCE = 20.0
MARK_TEXT = {"bits": "CAR-LoRA trained\ndown to 4-bit\n(INT8 / NF4 / FP4)",
             "prune_ratios": "CAR-LoRA trained\nat 10%",
             "skip_layers": "CAR-LoRA trained\nwith 2 skipped"}


def _fmt_strength(axis, s):
    if axis == "bits":
        return "BF16" if s >= 16 else f"INT{int(s)}"
    if axis == "prune_ratios":
        return f"{100 * s:.0f}%"
    return f"{int(s)}"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """mean/std over seeds of per-seed accuracy (skip orders averaged inside a seed first)."""
    per_seed = df.groupby(["axis", "strength", "arm", "seed"])["acc"].mean().reset_index()
    g = per_seed.groupby(["axis", "strength", "arm"])["acc"]
    return pd.DataFrame({"mean": g.mean(), "std": g.std().fillna(0.0), "n_seeds": g.size()}).reset_index()


def _plot(summ, arms, marks, path, suptitle):
    present = [a for a in arms if a in set(summ["arm"])]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (axis, spec) in zip(axs, AXES.items()):
        sub = summ[summ["axis"] == axis]
        strengths = sorted(sub["strength"].unique(), reverse=(axis == "bits"))
        xpos = {s: i for i, s in enumerate(strengths)}
        for arm in present:
            d = sub[sub["arm"] == arm].set_index("strength").reindex(strengths)
            st = STYLE[arm]
            x = [xpos[s] for s in strengths]
            ax.fill_between(x, d["mean"] - d["std"], d["mean"] + d["std"], color=st["color"], alpha=0.15, lw=0)
            ax.plot(x, d["mean"], color=st["color"], ls=st["ls"], lw=st.get("lw", 2.0),
                    marker="o", ms=5, label=st["label"])
        ax.axhline(CHANCE, color="#bdbdbd", lw=1, ls=":")
        ax.text(0, CHANCE - 1, "chance 20%", ha="left", va="top", fontsize=8, color="#666666")
        m = marks.get(axis)
        if m is not None and m in xpos:
            ax.axvline(xpos[m], color="#bdbdbd", lw=1, ls="--")
            ax.text(xpos[m] + 0.08, 11, MARK_TEXT[axis], fontsize=7.5, color="#666666")
        ax.set_xticks(range(len(strengths)), [_fmt_strength(axis, s) for s in strengths])
        ax.set_title(spec["title"], fontsize=11, color="#191919")
        ax.set_xlabel(spec["xlabel"] + "  →  stronger compression", fontsize=9, color="#666666")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bdbdbd")
        ax.tick_params(colors="#666666", labelsize=8.5)
    axs[0].set_ylabel("CSQA accuracy (%)", color="#666666")
    axs[0].set_ylim(10, 72)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(present), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(suptitle, y=1.0, fontsize=12, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(out: Path):
    out = Path(out)
    meta = json.loads((out / "sweep_meta.json").read_text())
    df = pd.read_csv(out / "sweep.csv")
    summ = summarize(df)
    summ.to_csv(out / "sweep_summary.csv", index=False)
    marks = meta["sweep"].get("train_marks", {})
    n_seeds = int(summ[summ["arm"] != "zero_shot"]["n_seeds"].max()) if (summ["arm"] != "zero_shot").any() else 1

    _plot(summ, ["zero_shot", "lora", "qlora_int8", "carlora"], marks, out / "sweep_main.png",
          f"How much accuracy survives as compression gets stronger (mean ± std over {n_seeds} seeds)")
    _plot(summ, ["lora", "carlora_quant_only", "carlora_struct_only", "carlora"], marks, out / "sweep_ablation.png",
          "Which training operators buy which robustness (ablation)")

    L = []
    L.append(f"# 압축 강도 스윕 리포트: `{out.name}`\n")
    L.append(f"- 원본 실행: `{meta['source']}` (학습 없이 저장된 어댑터를 평가만 다시 함)")
    L.append(f"- 평가 문항 수: {meta['n_eval']} · seed {n_seeds}개 평균 · GPU: {meta['gpu']} · "
             f"소요 {meta['total_seconds'] / 60:.1f}분")
    L.append(f"- 레이어 스킵은 건너뛸 레이어 조합 {meta['sweep']['skip_orders']}가지의 평균입니다 "
             "(k+1개 스킵은 k개 스킵의 레이어를 포함).")
    L.append("- 그림: `sweep_main.png` (LoRA vs QLoRA vs CAR-LoRA), `sweep_ablation.png` (학습 연산자 분해)\n")

    # retention: largest strength where accuracy >= 90% of the adapter's own uncompressed accuracy
    L.append("## 1. 한눈에 보기: 원래 성능의 90%를 지키는 최대 압축 강도\n")
    L.append("어댑터마다 압축이 없을 때 정확도의 90% 이상을 유지하는 가장 센 강도입니다. 오른쪽으로 갈수록 강건합니다.\n")
    arms = [a for a in ARM_ORDER if a in set(summ["arm"])]
    L.append("| 어댑터 | " + " | ".join(AXES[a]["ko"] for a in AXES) + " |")
    L.append("|---|" + "---|" * len(AXES))
    for arm in arms:
        cells = []
        for axis in AXES:
            sub = summ[(summ["axis"] == axis) & (summ["arm"] == arm)].sort_values(
                "strength", ascending=(axis != "bits"))
            if sub.empty:
                cells.append("–")
                continue
            ref = sub["mean"].iloc[0]
            ok = sub[sub["mean"] >= 0.9 * ref]
            # strongest contiguous strength from the start that still holds 90%
            best = sub["strength"].iloc[0]
            for s, v in zip(sub["strength"], sub["mean"]):
                if v >= 0.9 * ref:
                    best = s
                else:
                    break
            cells.append(_fmt_strength(axis, best) if len(ok) else "–")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L.append("")

    for i, (axis, spec) in enumerate(AXES.items(), start=2):
        sub = summ[summ["axis"] == axis]
        strengths = sorted(sub["strength"].unique(), reverse=(axis == "bits"))
        L.append(f"## {i}. {spec['ko']} 축 (정확도 %, 평균 ± seed 표준편차)\n")
        L.append("| 어댑터 | " + " | ".join(_fmt_strength(axis, s) for s in strengths) + " |")
        L.append("|---|" + "---|" * len(strengths))
        for arm in arms:
            d = sub[sub["arm"] == arm].set_index("strength")
            cells = []
            for s in strengths:
                if s not in d.index:
                    cells.append("–")
                elif d.loc[s, "n_seeds"] > 1:
                    cells.append(f"{d.loc[s, 'mean']:.1f} ± {d.loc[s, 'std']:.1f}")
                else:
                    cells.append(f"{d.loc[s, 'mean']:.1f}")
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
        if {"lora", "carlora"} <= set(sub["arm"]):
            a = sub[sub["arm"] == "carlora"].set_index("strength")["mean"]
            b = sub[sub["arm"] == "lora"].set_index("strength")["mean"]
            L.append("| **CAR-LoRA − LoRA (%p)** | " + " | ".join(f"**{a[s] - b[s]:+.1f}**" for s in strengths) + " |")
        L.append("")

    L.append("## 읽는 법\n")
    L.append("- 가로축 오른쪽으로 갈수록 압축이 세집니다. 선이 오래 평평할수록 그 어댑터가 압축을 잘 견딥니다.")
    L.append("- 회색 세로 점선은 CAR-LoRA가 학습 중에 실제로 겪은 가장 센 강도(양자화는 INT8·NF4·FP4로 4비트까지, 프루닝 10%, 스킵 2개)입니다. "
             "그 오른쪽은 학습 때 보지 못한 더 센 압축이라, 강건성이 '본 것 이상으로 일반화되는지'를 보여 줍니다.")
    L.append("- 20% 점선은 5지선다 찍기 수준입니다. 여기까지 내려오면 모델이 사실상 망가진 것입니다.")
    (out / "sweep_report.md").write_text("\n".join(L) + "\n")
    print(f"[report] {out / 'sweep_report.md'}", flush=True)


if __name__ == "__main__":
    write_report(Path(sys.argv[1]))
