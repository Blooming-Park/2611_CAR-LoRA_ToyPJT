"""Compression operators C_j used by CAR-LoRA (paper Sec. 3.1, 3.3, 4.1).

All operators are *simulated*: the base weights W0 are kept intact and a
compressed copy C(W0) is used in the forward pass.

- Quantization (INT-b, NF4, FP4): group-wise fake-quant (quantize -> dequantize).
- Structured pruning (SP): masks on MLP intermediate channels, applied to the
  base path AND the LoRA path (paper Eq. 4) through forward hooks.
- Layer skipping (LS): selected decoder layers return their input unchanged,
  so both the layer and its LoRA adapters are bypassed.

Backward modes (paper: "compression-forward, full precision-backward"):
- "full_precision": forward uses C(W0), the gradient w.r.t. the layer input uses W0.
- "compressed":     plain autograd through C(W0).
"""

from __future__ import annotations

import random
import types
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# bitsandbytes NF4 code book (normal-float quantiles, Dettmers et al. 2023)
NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
])
# FP4 (E2M1) representable magnitudes, normalised to [-1, 1]
_FP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]) / 6.0
FP4_CODE = torch.unique(torch.cat([-_FP4_POS, _FP4_POS]))

QUANT_OPS = {"int8", "int6", "int5", "int4", "int3", "int2", "nf4", "fp4"}
ALL_OPS = QUANT_OPS | {"bf16", "sp", "ls"}


def _grouped(w: torch.Tensor, group_size: int):
    out_f, in_f = w.shape
    pad = (-in_f) % group_size
    if pad:
        w = F.pad(w, (0, pad))
    return w.reshape(out_f, -1, group_size), in_f


def fake_quant(w: torch.Tensor, op: str, group_size: int = 64) -> torch.Tensor:
    """Return C_quant(W) (dequantized), same shape/dtype as w."""
    dtype = w.dtype
    g, in_f = _grouped(w.float(), group_size)
    absmax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    if op.startswith("int"):
        bits = int(op[3:])
        qmax = 2 ** (bits - 1) - 1
        s = absmax / qmax
        q = torch.clamp(torch.round(g / s), -(qmax + 1), qmax) * s
    elif op in ("nf4", "fp4"):
        code = (NF4_CODE if op == "nf4" else FP4_CODE).to(g.device)
        x = g / absmax  # in [-1, 1]
        idx = (x.unsqueeze(-1) - code).abs().argmin(dim=-1)
        q = code[idx] * absmax
    else:
        raise ValueError(op)
    q = q.reshape(w.shape[0], -1)[:, :in_f]
    return q.to(dtype)


class _STELinear(torch.autograd.Function):
    """y = x @ Wc^T in forward; dL/dx = g @ W0 in backward (full-precision backward)."""

    @staticmethod
    def forward(ctx, x, wc, w0, bias):
        ctx.save_for_backward(w0)
        return F.linear(x, wc, bias)

    @staticmethod
    def backward(ctx, g):
        (w0,) = ctx.saved_tensors
        return g @ w0.to(g.dtype), None, None, None


def _patched_forward(self, x):
    wc = getattr(self, "_carlora_wc", None)
    if wc is None:
        return F.linear(x, self.weight, self.bias)
    if self._carlora_ste and torch.is_grad_enabled() and x.requires_grad:
        return _STELinear.apply(x, wc, self.weight, self.bias)
    return F.linear(x, wc, self.bias)


def find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    best = None
    for name, m in model.named_modules():
        if name.endswith("layers") and isinstance(m, nn.ModuleList):
            best = m
    if best is None:
        raise RuntimeError("decoder layers not found")
    return best


class CompressionManager:
    """Applies / removes one compression operator on a (PEFT-wrapped) model."""

    def __init__(self, model: nn.Module, backward: str = "full_precision",
                 group_size: int = 64, prune_ratio: float = 0.2, skip_layers: int = 2):
        self.model = model
        self.group_size = group_size
        self.prune_ratio = prune_ratio
        self.skip_layers = skip_layers
        self.layers = find_decoder_layers(model)
        self.linears: Dict[str, nn.Linear] = {}
        for name, m in model.named_modules():
            base = getattr(m, "base_layer", None)
            if isinstance(base, nn.Linear) and name.split(".")[-1] in TARGET_MODULES:
                self.linears[name] = base
        if not self.linears:  # model without adapters (should not happen in this project)
            for name, m in model.named_modules():
                if isinstance(m, nn.Linear) and name.split(".")[-1] in TARGET_MODULES:
                    self.linears[name] = m
        for lin in self.linears.values():
            lin._carlora_wc = None
            lin._carlora_ste = backward == "full_precision"
            lin.forward = types.MethodType(_patched_forward, lin)
        self._hooks: List = []
        self._prune_masks = self._build_prune_masks()
        self.fixed_skip: Optional[List[int]] = None  # set by the strength sweep (nested layer choice)
        self.current = "bf16"

    # ---- structured pruning masks (fixed, from W0 magnitude) ----
    def _build_prune_masks(self) -> Dict[int, torch.Tensor]:
        masks = {}
        for i, layer in enumerate(self.layers):
            up = _base(layer.mlp.up_proj)
            gate = _base(layer.mlp.gate_proj)
            score = up.weight.float().norm(dim=1) * gate.weight.float().norm(dim=1)
            k = int(round(self.prune_ratio * score.numel()))
            mask = torch.ones_like(score)
            if k > 0:
                mask[score.topk(k, largest=False).indices] = 0.0
            masks[i] = mask
        return masks

    def set_prune_ratio(self, ratio: float):
        """Rebuild masks for a new ratio. Masks are nested: a higher ratio prunes a superset."""
        self.prune_ratio = ratio
        self._prune_masks = self._build_prune_masks()

    def apply(self, op: str, rng: Optional[random.Random] = None):
        self.restore()
        self.current = op
        if op == "bf16":
            return
        if op in QUANT_OPS:
            for lin in self.linears.values():
                lin._carlora_wc = fake_quant(lin.weight.data, op, self.group_size)
        elif op == "sp":
            for i, layer in enumerate(self.layers):
                m = self._prune_masks[i]
                row_hook = _make_row_hook(m)
                self._hooks.append(layer.mlp.up_proj.register_forward_hook(row_hook))
                self._hooks.append(layer.mlp.gate_proj.register_forward_hook(row_hook))
                self._hooks.append(layer.mlp.down_proj.register_forward_pre_hook(_make_col_hook(m)))
        elif op == "ls":
            rng = rng or random.Random(0)
            n = len(self.layers)
            # keep the first and last layer, skip `skip_layers` of the middle ones
            if self.fixed_skip is not None:
                chosen = list(self.fixed_skip)
            else:
                chosen = rng.sample(range(1, n - 1), min(self.skip_layers, n - 2))
            for i in chosen:
                self._hooks.append(self.layers[i].register_forward_hook(_skip_hook, with_kwargs=True))
            self.skipped = sorted(chosen)
        else:
            raise ValueError(op)

    def restore(self):
        for lin in self.linears.values():
            lin._carlora_wc = None
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self.current = "bf16"

    @torch.no_grad()
    def relative_error(self, op: str) -> float:
        """||C(W0) - W0||_F / ||W0||_F over all target linears (sanity check)."""
        if op not in QUANT_OPS:
            return float("nan")
        num = den = 0.0
        for lin in self.linears.values():
            w = lin.weight.data.float()
            num += (fake_quant(lin.weight.data, op, self.group_size).float() - w).pow(2).sum().item()
            den += w.pow(2).sum().item()
        return (num / den) ** 0.5


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _base(m):
    return getattr(m, "base_layer", m)


def _make_row_hook(mask):
    def hook(module, inputs, output):
        return output * mask.to(output.device, output.dtype)
    return hook


def _make_col_hook(mask):
    def hook(module, inputs):
        x = inputs[0]
        return (x * mask.to(x.device, x.dtype),) + tuple(inputs[1:])
    return hook


def _skip_hook(module, args, kwargs, output):
    h_in = args[0] if args else kwargs["hidden_states"]
    if isinstance(output, tuple):
        return (h_in,) + tuple(output[1:])
    return h_in
