"""CommonsenseQA loading and prompt formatting.

Each example becomes a prompt ending in "Answer:" and a single target letter
(" A" .. " E"). The task loss is -log p(y | q) on that letter token.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List

import torch
from datasets import load_dataset

LETTERS = ["A", "B", "C", "D", "E"]


def format_prompt(ex: Dict) -> str:
    lines = [f"Question: {ex['question']}"]
    for label, text in zip(ex["choices"]["label"], ex["choices"]["text"]):
        lines.append(f"{label}. {text}")
    lines.append("Answer:")
    return "\n".join(lines)


def letter_token_ids(tokenizer) -> List[int]:
    ids = []
    for L in LETTERS:
        toks = tokenizer(" " + L, add_special_tokens=False)["input_ids"]
        ids.append(toks[-1])
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"answer letters do not map to distinct tokens: {ids}")
    return ids


def subsample(rows: List[Dict], fraction: float, seed: int = 1234) -> List[Dict]:
    if fraction >= 1.0:
        return rows
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n = max(1, math.ceil(len(rows) * fraction))
    return [rows[i] for i in sorted(idx[:n])]


def load_csqa(train_fraction: float, eval_fraction: float, dataset_name: str = "tau/commonsense_qa"):
    if Path(dataset_name).is_dir():  # local copy: <dir>/train.jsonl, <dir>/validation.jsonl
        files = {k: str(Path(dataset_name) / f"{k}.jsonl") for k in ("train", "validation")}
        ds = load_dataset("json", data_files=files)
    else:
        ds = load_dataset(dataset_name)
    train = [dict(r) for r in ds["train"]]
    # official test labels are hidden -> the validation split is our test set
    val = [dict(r) for r in ds["validation"]]
    return subsample(train, train_fraction), subsample(val, eval_fraction)


class Batcher:
    def __init__(self, tokenizer, max_length: int = 256):
        self.tok = tokenizer
        self.max_length = max_length
        self.letter_ids = letter_token_ids(tokenizer)

    def __call__(self, rows: List[Dict]) -> Dict[str, torch.Tensor]:
        prompts = [format_prompt(r) for r in rows]
        enc = self.tok(prompts, padding=True, truncation=True, max_length=self.max_length,
                       return_tensors="pt", add_special_tokens=True)
        last = enc["attention_mask"].sum(dim=1) - 1  # right padding
        y = torch.tensor([LETTERS.index(r["answerKey"]) for r in rows])
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "last": last, "label_idx": y,
                "label_tok": torch.tensor([self.letter_ids[i] for i in y.tolist()])}


def batches(rows: List[Dict], batch_size: int, shuffle: bool, seed: int):
    idx = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), batch_size):
        yield [rows[j] for j in idx[i:i + batch_size]]
