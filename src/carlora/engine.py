"""Model setup, CAR-LoRA bi-level training loop, and evaluation.

Training objective (paper Eq. 3):
    min_{A,B}  E_{C_j ~ p(C)} [ L_task( C_j(theta_0) + BA ) ]
approximated by a bi-level loop:
    outer: sample C_j ~ Uniform(train_ops)      (every `inner_steps` steps)
    inner: `inner_steps` AdamW steps on A, B with the base compressed by C_j
Plain LoRA / specialised "QLoRA" baselines are the special case of a single op.
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from .compress import TARGET_MODULES, CompressionManager
from .data import Batcher, batches


def device_and_dtype():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def build_model(cfg: Dict, seed: int):
    device, dtype = device_and_dtype()
    torch.manual_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=dtype).to(device)
    base.config.use_cache = False
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # keep LoRA params in fp32 for stable optimisation
    cm = CompressionManager(model, backward=cfg["backward"], group_size=cfg["group_size"],
                            prune_ratio=cfg["prune_ratio"], skip_layers=cfg["skip_layers"])
    return model, cm, device


def answer_logits(model, batch, device):
    out = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
    logits = out.logits
    rows = torch.arange(logits.size(0), device=device)
    return logits[rows, batch["last"].to(device)].float()  # (B, vocab)


def train_arm(model, cm: CompressionManager, tok, train_rows: List[Dict], arm: Dict, cfg: Dict,
              seed: int, device, log: Optional[list] = None) -> Dict:
    batcher = Batcher(tok, cfg["max_length"])
    bs = cfg["batch_size"]
    steps_per_epoch = math.ceil(len(train_rows) / bs)
    total = steps_per_epoch * arm["epochs"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total))))
    rng = random.Random(seed)
    ops = arm["train_ops"]
    model.train()
    step, t0, op_counts = 0, time.time(), {o: 0 for o in ops}
    for epoch in range(arm["epochs"]):
        for rows in batches(train_rows, bs, shuffle=True, seed=seed * 1000 + epoch):
            if step % cfg["inner_steps"] == 0:  # outer loop: sample C_j
                op = rng.choice(ops)
                cm.apply(op, rng)
                op_counts[op] += 1
            batch = batcher(rows)
            logits = answer_logits(model, batch, device)
            loss = F.cross_entropy(logits, batch["label_tok"].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step} (op={cm.current})")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if log is not None and (step % cfg["log_every"] == 0 or step == total - 1):
                log.append({"arm": arm["name"], "seed": seed, "step": step, "epoch": epoch,
                            "op": cm.current, "loss": loss.item(), "lr": sched.get_last_lr()[0]})
            step += 1
    cm.restore()
    model.eval()
    return {"steps": step, "train_seconds": time.time() - t0, "outer_samples": op_counts}


@torch.no_grad()
def evaluate(model, cm: CompressionManager, tok, rows: List[Dict], op: str, cfg: Dict, device,
             use_adapter: bool = True) -> Dict:
    batcher = Batcher(tok, cfg["max_length"])
    letter_ids = torch.tensor(batcher.letter_ids, device=device)
    cm.apply(op, random.Random(cfg["eval_skip_seed"]))
    correct, nll, n = 0, 0.0, 0
    ctx = model.disable_adapter() if not use_adapter else _null()
    with ctx:
        for chunk in batches(rows, cfg["eval_batch_size"], shuffle=False, seed=0):
            batch = batcher(chunk)
            logits = answer_logits(model, batch, device)
            pred = logits[:, letter_ids].argmax(dim=-1).cpu()
            correct += (pred == batch["label_idx"]).sum().item()
            nll += F.cross_entropy(logits, batch["label_tok"].to(device), reduction="sum").item()
            n += len(chunk)
    cm.restore()
    return {"acc": 100.0 * correct / n, "nll": nll / n, "n": n}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def lora_state(model) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def delta_w_distance(sa: Dict[str, torch.Tensor], sb: Dict[str, torch.Tensor], scaling: float) -> float:
    """eps_gen proxy: sqrt(sum_l ||B_a A_a - B_b A_b||_F^2) * scaling (paper Thm. 1)."""
    total = 0.0
    for k in sa:
        if "lora_A" not in k:
            continue
        kb = k.replace("lora_A", "lora_B")
        da = sa[kb].float() @ sa[k].float()
        db = sb[kb].float() @ sb[k].float()
        total += (da - db).pow(2).sum().item()
    return scaling * math.sqrt(total)
