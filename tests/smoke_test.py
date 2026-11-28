"""Offline smoke test: tiny random Qwen2 model + synthetic CSQA-style data, run on CPU.

Checks that the compression operators behave as intended and that the whole
pipeline (train every arm -> evaluation matrix -> report) runs end to end.
It does NOT check accuracy. Usage:  python tests/smoke_test.py
"""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from carlora.compress import FP4_CODE, NF4_CODE, fake_quant  # noqa: E402


def check_quant():
    w = torch.randn(64, 200)
    errs = {op: ((fake_quant(w, op) - w).norm() / w.norm()).item() for op in ["int8", "nf4", "int4", "int3", "int2"]}
    assert errs["int8"] < errs["int4"] < errs["int3"] < errs["int2"], errs
    assert fake_quant(w, "int8").shape == w.shape
    for op, code in (("nf4", NF4_CODE), ("fp4", FP4_CODE)):
        g = fake_quant(w[:, :64], op, 64)
        normed = g / w[:, :64].abs().amax(dim=1, keepdim=True)
        assert torch.isclose(normed.unsqueeze(-1), code).any(-1).all(), op
    print("[ok] quantizers", {k: round(v, 4) for k, v in errs.items()})


def check_operators(model_dir: Path):
    """STE backward, SP masking of the LoRA path (Eq. 4), and LS bypass."""
    import random as _r

    import torch.nn.functional as F

    from carlora.compress import CompressionManager, _STELinear
    from carlora.engine import build_model

    # (1) full-precision backward: forward with C(W0), dL/dx with W0
    x = torch.randn(3, 8, requires_grad=True)
    w0 = torch.randn(5, 8)
    wc = fake_quant(w0, "int2", 8)
    y = _STELinear.apply(x, wc, w0, None)
    assert torch.allclose(y, F.linear(x, wc))
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones(3, 5) @ w0)

    cfg = {"model": str(model_dir), "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0,
           "backward": "full_precision", "group_size": 64, "prune_ratio": 0.25, "skip_layers": 2}
    model, cm, dev = build_model(cfg, seed=0)
    for n, p in model.named_parameters():  # make LoRA non-zero so the masking is visible
        if "lora_B" in n:
            p.data.normal_()
    layer = cm.layers[1]
    up = layer.mlp.up_proj
    wdtype = up.base_layer.weight.dtype
    h = torch.randn(2, 64, device=dev, dtype=wdtype)
    cm.apply("sp")
    out = up(h)
    mask = cm._prune_masks[1].to(dev)
    assert (out[:, mask == 0] == 0).all() and (out[:, mask == 1] != 0).any()
    cm.restore()
    assert (up(h)[:, mask == 0] != 0).any()
    # (2) quantization replaces the base weight in forward
    base = up.base_layer
    cm.apply("int2")
    assert not torch.allclose(base(h), F.linear(h, base.weight))
    cm.restore()
    assert torch.allclose(base(h), F.linear(h, base.weight))
    # (3) layer skipping returns the layer input
    cm.apply("ls", _r.Random(0))
    assert len(cm.skipped) == 2 and 0 not in cm.skipped and len(cm.layers) - 1 not in cm.skipped
    ids = torch.randint(0, 50, (1, 6), device=dev)
    hs = model(input_ids=ids, output_hidden_states=True).hidden_states
    for i in cm.skipped:
        assert torch.allclose(hs[i], hs[i + 1]), i
    cm.restore()
    print("[ok] STE backward, SP masks base+LoRA, quant swap, LS bypass")


def check_sweep(model_dir: Path, data_dir: Path):
    """Strength sweep on the smoke adapters; reloaded adapters must reproduce run.py's numbers."""
    import pandas as pd

    cmd = [sys.executable, str(ROOT / "scripts" / "sweep.py"), "--source", str(ROOT / "results" / "smoke"),
           "--run-name", "smoke_sweep", "--model", str(model_dir), "--dataset", str(data_dir),
           "--set", "bits=[16,8,4,2]", "prune_ratios=[0.0,0.1,0.3]", "skip_layers=[0,1,2]", "skip_orders=2"]
    subprocess.run(cmd, check=True)
    out = ROOT / "results" / "smoke_sweep"
    sw = pd.read_csv(out / "sweep.csv")
    m = pd.read_csv(ROOT / "results" / "smoke" / "metrics.csv")
    for (arm, seed, axis, strength, op) in [("lora", 0, "bits", 16, "bf16"), ("carlora", 0, "bits", 8, "int8"),
                                            ("carlora", 0, "prune_ratios", 0.1, "sp"),
                                            ("zero_shot", 0, "bits", 4, "int4")]:
        a = sw[(sw.arm == arm) & (sw.seed == seed) & (sw.axis == axis) & (sw.strength == strength)].iloc[0]
        b = m[(m.arm == arm) & (m.seed == seed) & (m.eval_op == op)].iloc[0]
        assert abs(a["acc"] - b["acc"]) < 1e-6 and abs(a["nll"] - b["nll"]) < 1e-4, (arm, axis, strength, a, b)
    # nested skips: 2 orders per k>0
    assert (sw[(sw.axis == "skip_layers") & (sw.strength == 2)].groupby(["arm", "seed"]).size() == 2).all()
    for f in ("sweep_report.md", "sweep_main.png", "sweep_ablation.png", "sweep_summary.csv"):
        assert (out / f).exists(), f
    print((out / "sweep_report.md").read_text())
    print("[ok] sweep reproduces run.py numbers from saved adapters")


def make_tiny_model(d: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    words = ["<pad>", "<unk>", "Question", ":", "Answer", ".", "A", "B", "C", "D", "E"] + [f"w{i}" for i in range(200)]
    vocab = {w: i for i, w in enumerate(words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>")
    tok.save_pretrained(d)
    cfg = Qwen2Config(vocab_size=len(words), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).save_pretrained(d)


def make_data(d: Path):
    rng = random.Random(0)
    for split, n in (("train", 600), ("validation", 200)):
        with open(d / f"{split}.jsonl", "w") as f:
            for _ in range(n):
                ans = rng.randrange(5)
                key = f"w{rng.randrange(100)}"
                texts = [f"w{rng.randrange(100, 200)}" for _ in range(5)]
                texts[ans] = key  # learnable: the answer word appears in the question
                q = " ".join([f"w{rng.randrange(100, 200)}" for _ in range(4)] + [key])
                f.write(json.dumps({"question": q, "choices": {"label": list("ABCDE"), "text": texts},
                                    "answerKey": "ABCDE"[ans]}) + "\n")


def main():
    check_quant()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "model").mkdir()
        (t / "data").mkdir()
        make_tiny_model(t / "model")
        make_data(t / "data")
        check_operators(t / "model")
        cmd = [sys.executable, str(ROOT / "scripts" / "run.py"), "--config", str(ROOT / "configs" / "preflight.yaml"),
               "--model", str(t / "model"), "--dataset", str(t / "data"), "--run-name", "smoke",
               "--set", "train_fraction=1.0", "eval_fraction=1.0", "inner_steps=5", "lr=0.002",
               "--epochs-scale", "0.4"]
        subprocess.run(cmd, check=True)
        rep = ROOT / "results" / "smoke" / "report.md"
        assert rep.exists()
        print(rep.read_text())
        assert "FAIL" not in rep.read_text().split("## 2.")[0], "a sanity check failed"
        check_sweep(t / "model", t / "data")
    print("[ok] smoke test passed")


if __name__ == "__main__":
    main()
