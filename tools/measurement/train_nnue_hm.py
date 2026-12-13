#!/usr/bin/env python3
"""Apple Silicon (Mac mini M4 MPS) trainer for Koi HalfKA-HM NNUE (v9..v14).

Supports every modern Koi HalfKA-HM architecture in one unified pipeline:

* ``v9``  : ``halfka-hm-v2`` (7680 inputs), dual SCReLU -> 8-bucket linear head
* ``v10`` : ``v9`` + 8-bucket SCReLU L1 residual head
* ``v11`` : ``v10`` + 8-bucket dual-activation ``[SCReLU(L1), CReLU(L1)]`` L2 residual head
* ``v12`` : ``halfka-hm-v2`` pairwise CReLU (``a_i * a_{i + H/2}``) + v11 dual-L2 residual head
* ``v13`` : ``v11`` + direct PSQT (``int16`` per feature x 8 buckets, scale 16)
* ``v14`` : ``halfka-hm32-v1`` (32 king buckets, 24576 inputs) + v11 dual-L2 residual head

Optimized specifically for Apple Silicon M4 / PyTorch MPS unified memory:

1. **Pre-folded factorizer + single fused Metal embedding**: folds the shared
   768-feature factorizer into the king-bucketed table once per step and
   evaluates both perspectives in one ``int32`` ``F.embedding`` gather over a
   single zero padding row (eliminating ``EmbeddingBag(..., per_sample_weights)``
   CPU fallbacks and per-batch ``torch.remainder`` calls).
2. **Dense Metal/AMX GEMM + bucket gather**: evaluates all 8 output buckets via
   one ``F.linear`` GEMM and gathers the active bucket, replacing memory-bound
   per-batch ``weight[buckets]`` + ``torch.bmm`` materializations (~67x less
   head memory traffic).
3. **Zero per-batch GPU->CPU syncs**: accumulates training loss in a 0-D device
   tensor, synchronizing only once per epoch.
4. **Unified-memory staging & async mmap prefetch**: stages datasets fitting in
   ``--device-cache-mb`` directly on MPS/CUDA, and streams huge mmap corpora
   through a double-buffered background thread pool.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import inspect
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    nn = None
    F = None

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import hm_dataset  # noqa: E402

MAGIC = b"KOI-NNUE"
QUANTIZATION = b"int16/int8"
OUTPUT_BUCKETS = 8
PSQT_QUANT_SCALE = 16
SUPPORTED_VERSIONS = (9, 10, 11, 12, 13, 14)
DEFAULT_QA = 255
DEFAULT_QB = 64
DEFAULT_EVAL_SCALE = 400
MAX_EVAL_SCALE = 2000
MAX_SCORE_CP = 20000
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
INT16_MAX_DELTA_TERMS = 34  # Matches C++ kMaxActivePlusDeltaTerms in src/koi/nnue.cpp
_MPS_EMBED_MAX_ELEMS = 16 * 1024 * 1024


class HmTrainerError(RuntimeError):
    """User-facing error raised on invalid CLI flags, datasets, or containers."""


def log(message: str) -> None:
    print(message, flush=True)


def _same_path(left: pathlib.Path | str, right: pathlib.Path | str) -> bool:
    lp, rp = pathlib.Path(left), pathlib.Path(right)
    try:
        return os.path.normcase(str(lp.resolve(strict=False))) == os.path.normcase(
            str(rp.resolve(strict=False))
        )
    except OSError:
        return os.path.normcase(os.path.abspath(lp)) == os.path.normcase(os.path.abspath(rp))


def _mps_available() -> bool:
    return bool(
        torch is not None
        and hasattr(torch, "backends")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def _sync_device(device: "torch.device") -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _empty_device_cache(device: "torch.device") -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def resolve_device(requested: str = "auto") -> "torch.device":
    if torch is None:
        raise HmTrainerError("PyTorch is required for HalfKA-HM training; install torch")
    pref = requested.strip().lower()
    if pref in ("", "auto"):
        pref = os.environ.get("KOI_NNUE_DEVICE", "auto").strip().lower() or "auto"
    if pref not in ("auto", "cpu", "cuda", "mps"):
        raise HmTrainerError(f"unsupported device {pref!r}; expected auto, cpu, cuda, or mps")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise HmTrainerError("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    if pref == "mps":
        if not _mps_available():
            raise HmTrainerError("--device mps requested but Apple Silicon MPS is not available")
        return torch.device("mps")
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def version_feature_set(version: int) -> str:
    if version == 14:
        return hm_dataset.HM32_FEATURE_SET
    if version in (9, 10, 11, 12, 13):
        return hm_dataset.HM10_FEATURE_SET
    raise HmTrainerError(f"unsupported HalfKA-HM version {version}; expected one of {SUPPORTED_VERSIONS}")


def _embed_sum_padded(
    eff_weight: "torch.Tensor",
    indices: "torch.Tensor",
    pad_idx: int,
    *,
    force_gather: bool = False,
) -> "torch.Tensor":
    """Sum active feature rows for ``(B, P)`` int32 indices where ``pad_idx`` is zero row."""
    if not force_gather and indices.device.type != "mps":
        return F.embedding_bag(indices, eff_weight, mode="sum", padding_idx=pad_idx)
    batch_rows, pad_len = indices.shape
    width = eff_weight.shape[1]
    chunk_rows = max(1, _MPS_EMBED_MAX_ELEMS // max(1, pad_len * width))
    if batch_rows <= chunk_rows:
        return F.embedding(indices, eff_weight, padding_idx=pad_idx).sum(dim=1)
    parts = [
        F.embedding(indices[s : s + chunk_rows], eff_weight, padding_idx=pad_idx).sum(dim=1)
        for s in range(0, batch_rows, chunk_rows)
    ]
    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Model (v9..v14)
# ---------------------------------------------------------------------------


if nn is not None:

    class KoiHalfkaHmNet(nn.Module):
        """Unified Apple-Silicon-optimized HalfKA-HM model supporting v9..v14."""

        def __init__(
            self,
            version: int = 11,
            hidden_units: int = 256,
            l1_units: int = 16,
            l2_units: int = 32,
            *,
            qa: int = DEFAULT_QA,
            qb: int = DEFAULT_QB,
            eval_scale: int = DEFAULT_EVAL_SCALE,
        ) -> None:
            super().__init__()
            if version not in SUPPORTED_VERSIONS:
                raise HmTrainerError(f"unsupported version {version}")
            if hidden_units < 32 or hidden_units > 8192 or hidden_units % 2 != 0:
                raise HmTrainerError("hidden_units must be even and in 32..8192")
            if version >= 10 and (l1_units < 8 or l1_units > 128 or l1_units % 4 != 0):
                raise HmTrainerError("l1_units must be in 8..128 and divisible by 4")
            if version >= 11 and (l2_units < 8 or l2_units > 128 or l2_units % 4 != 0):
                raise HmTrainerError("l2_units must be in 8..128 and divisible by 4")
            if qa < 1 or qa > 255 or qb < 1 or qb > 255:
                raise HmTrainerError("qa and qb must be in 1..255")
            if eval_scale < 1 or eval_scale > MAX_EVAL_SCALE:
                raise HmTrainerError(f"eval_scale must be in 1..{MAX_EVAL_SCALE}")

            self.version = version
            self.feature_set = version_feature_set(version)
            self.num_buckets, self.input_units = hm_dataset.feature_spec(self.feature_set)
            self.pad_idx = self.input_units
            self.hidden_units = hidden_units
            self.is_pairwise = version == 12
            self.has_l1 = version >= 10
            self.has_l2 = version >= 11
            self.has_psqt = version == 13
            self.l1_units = l1_units if self.has_l1 else 0
            self.l2_units = l2_units if self.has_l2 else 0
            self.head_in = hidden_units if self.is_pairwise else (2 * hidden_units)
            self.qa = qa
            self.qb = qb
            self.eval_scale = eval_scale

            # Feature transformer + shared 768-feature factorizer.
            ft_scale = 1.0 / math.sqrt(32.0 * hidden_units)
            self.feature = nn.Parameter(torch.empty(self.input_units, hidden_units))
            nn.init.uniform_(self.feature, -ft_scale, ft_scale)
            self.factorizer = nn.Parameter(torch.zeros(768, hidden_units))
            self.hidden_bias = nn.Parameter(torch.zeros(hidden_units))
            self.register_buffer("_zero_ft_row", torch.zeros(1, hidden_units), persistent=False)

            # Skip head (shared base + per-bucket delta, folded into 1 dense GEMM).
            skip_scale = 1.0 / math.sqrt(self.head_in)
            self.skip_base = nn.Parameter(torch.empty(1, self.head_in))
            nn.init.uniform_(self.skip_base, -skip_scale, skip_scale)
            self.skip_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.head_in))
            self.out_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

            # Optional L1 residual head (v10..v14).
            if self.has_l1:
                l1_scale = 1.0 / math.sqrt(self.head_in)
                self.l1_base = nn.Parameter(torch.empty(1, self.l1_units, self.head_in))
                nn.init.uniform_(self.l1_base, -l1_scale, l1_scale)
                self.l1_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l1_units, self.head_in))
                self.l1_bias_base = nn.Parameter(torch.zeros(1, self.l1_units))
                self.l1_bias_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l1_units))
                res1_scale = 0.5 / math.sqrt(self.l1_units)
                self.res1_base = nn.Parameter(torch.empty(1, self.l1_units))
                nn.init.uniform_(self.res1_base, -res1_scale, res1_scale)
                self.res1_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l1_units))

            # Optional dual-activation L2 residual head (v11..v14).
            if self.has_l2:
                two_l1 = 2 * self.l1_units
                l2_scale = 1.0 / math.sqrt(two_l1)
                self.l2_base = nn.Parameter(torch.empty(1, self.l2_units, two_l1))
                nn.init.uniform_(self.l2_base, -l2_scale, l2_scale)
                self.l2_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l2_units, two_l1))
                self.l2_bias_base = nn.Parameter(torch.zeros(1, self.l2_units))
                self.l2_bias_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l2_units))
                res2_scale = 0.5 / math.sqrt(self.l2_units)
                self.res2_base = nn.Parameter(torch.empty(1, self.l2_units))
                nn.init.uniform_(self.res2_base, -res2_scale, res2_scale)
                self.res2_delta = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, self.l2_units))

            # Optional direct PSQT head (v13) in eval_scale units (0.5 * (own - opp)).
            if self.has_psqt:
                self.psqt = nn.Parameter(torch.zeros(self.input_units, OUTPUT_BUCKETS))
                self.psqt_factorizer = nn.Parameter(torch.zeros(768, OUTPUT_BUCKETS))
                self.register_buffer("_zero_psqt_row", torch.zeros(1, OUTPUT_BUCKETS), persistent=False)

        def effective_feature_weight(self) -> "torch.Tensor":
            return self.feature + self.factorizer.repeat(self.num_buckets, 1)

        def effective_psqt_weight(self) -> "torch.Tensor":
            return self.psqt + self.psqt_factorizer.repeat(self.num_buckets, 1)

        def forward(
            self,
            own_idx: "torch.Tensor",
            opp_idx: "torch.Tensor",
            buckets: "torch.Tensor",
            *,
            force_gather: bool = False,
        ) -> "torch.Tensor":
            batch_n = own_idx.shape[0]
            eff_ft = torch.cat(
                [self.effective_feature_weight(), self._zero_ft_row.to(dtype=self.feature.dtype)],
                dim=0,
            )
            both_idx = torch.cat([own_idx, opp_idx], dim=0)
            both_h = _embed_sum_padded(eff_ft, both_idx, self.pad_idx, force_gather=force_gather)
            own_raw, opp_raw = both_h.chunk(2, dim=0)
            own = torch.clamp(own_raw + self.hidden_bias, 0.0, 1.0)
            opp = torch.clamp(opp_raw + self.hidden_bias, 0.0, 1.0)

            if self.is_pairwise:
                half = self.hidden_units // 2
                x = torch.cat([own[:, :half] * own[:, half:], opp[:, :half] * opp[:, half:]], dim=1)
            else:
                x = torch.cat([own * own, opp * opp], dim=1)

            b64 = buckets.to(torch.int64).unsqueeze(1)  # (B, 1)
            w_skip = self.skip_base + self.skip_delta  # (8, head_in)
            out = F.linear(x, w_skip, self.out_bias).gather(1, b64).squeeze(1)

            if self.has_l1:
                w_l1 = (self.l1_base + self.l1_delta).reshape(OUTPUT_BUCKETS * self.l1_units, self.head_in)
                b_l1 = (self.l1_bias_base + self.l1_bias_delta).reshape(OUTPUT_BUCKETS * self.l1_units)
                l1_all = F.linear(x, w_l1, b_l1).view(batch_n, OUTPUT_BUCKETS, self.l1_units)
                b_l1_idx = b64.unsqueeze(2).expand(batch_n, 1, self.l1_units)
                c1 = torch.clamp(l1_all.gather(1, b_l1_idx).squeeze(1), 0.0, 1.0)
                c1_sq = c1 * c1
                w_res1 = self.res1_base + self.res1_delta
                out = out + F.linear(c1_sq, w_res1).gather(1, b64).squeeze(1)

                if self.has_l2:
                    l2_in = torch.cat([c1_sq, c1], dim=1)
                    two_l1 = 2 * self.l1_units
                    w_l2 = (self.l2_base + self.l2_delta).reshape(OUTPUT_BUCKETS * self.l2_units, two_l1)
                    b_l2 = (self.l2_bias_base + self.l2_bias_delta).reshape(OUTPUT_BUCKETS * self.l2_units)
                    l2_all = F.linear(l2_in, w_l2, b_l2).view(batch_n, OUTPUT_BUCKETS, self.l2_units)
                    b_l2_idx = b64.unsqueeze(2).expand(batch_n, 1, self.l2_units)
                    c2 = torch.clamp(l2_all.gather(1, b_l2_idx).squeeze(1), 0.0, 1.0)
                    c2_sq = c2 * c2
                    w_res2 = self.res2_base + self.res2_delta
                    out = out + F.linear(c2_sq, w_res2).gather(1, b64).squeeze(1)

            if self.has_psqt:
                eff_psqt = torch.cat(
                    [self.effective_psqt_weight(), self._zero_psqt_row.to(dtype=self.psqt.dtype)],
                    dim=0,
                )
                both_p = _embed_sum_padded(eff_psqt, both_idx, self.pad_idx, force_gather=force_gather)
                own_p, opp_p = both_p.chunk(2, dim=0)
                psqt_out = 0.5 * (own_p - opp_p).gather(1, b64).squeeze(1)
                out = out + psqt_out

            return out

        @torch.no_grad()
        def project_quant_bounds_(self) -> None:
            """Keep weights inside exportable int8/int16 bounds (and int16-safe FT range)."""
            int8_lim = 127.0 / float(self.qb)
            # Keep folded FT weights + bias safely inside int16 accumulator range:
            # 34 * max(|w_q|) + max(|b_q|) <= 32767.
            ft_total_lim = min(32767.0 / float(self.qa), 30000.0 / float(INT16_MAX_DELTA_TERMS * self.qa))
            self.feature.clamp_(-ft_total_lim * 0.75, ft_total_lim * 0.75)
            self.factorizer.clamp_(-ft_total_lim * 0.25, ft_total_lim * 0.25)
            self.hidden_bias.clamp_(-2000.0 / float(self.qa), 2000.0 / float(self.qa))
            self.skip_base.clamp_(-int8_lim * 0.75, int8_lim * 0.75)
            self.skip_delta.clamp_(-int8_lim * 0.25, int8_lim * 0.25)
            if self.has_l1:
                self.l1_base.clamp_(-int8_lim * 0.75, int8_lim * 0.75)
                self.l1_delta.clamp_(-int8_lim * 0.25, int8_lim * 0.25)
                res_lim = 32767.0 / float(self.qb)
                self.res1_base.clamp_(-res_lim * 0.75, res_lim * 0.75)
                self.res1_delta.clamp_(-res_lim * 0.25, res_lim * 0.25)
            if self.has_l2:
                self.l2_base.clamp_(-int8_lim * 0.75, int8_lim * 0.75)
                self.l2_delta.clamp_(-int8_lim * 0.25, int8_lim * 0.25)
                res_lim = 32767.0 / float(self.qb)
                self.res2_base.clamp_(-res_lim * 0.75, res_lim * 0.75)
                self.res2_delta.clamp_(-res_lim * 0.25, res_lim * 0.25)
            if self.has_psqt:
                psqt_lim = 32767.0 / float(self.eval_scale * PSQT_QUANT_SCALE)
                self.psqt.clamp_(-psqt_lim * 0.75, psqt_lim * 0.75)
                self.psqt_factorizer.clamp_(-psqt_lim * 0.25, psqt_lim * 0.25)

else:  # pragma: no cover

    class KoiHalfkaHmNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise HmTrainerError("PyTorch is required for HalfKA-HM training; install torch")


# ---------------------------------------------------------------------------
# Quantization, Container Packing, Warm-Start, and Exact C++ Integer Reference
# ---------------------------------------------------------------------------


def _c_div(num: np.ndarray, den: int) -> np.ndarray:
    """Exact int64 C++ truncating-toward-zero integer division."""
    return np.sign(num) * (np.abs(num) // int(den))


def quantize_hm(model: "KoiHalfkaHmNet") -> dict[str, Any]:
    """Quantize a float ``KoiHalfkaHmNet`` into exact C++ integer tensors."""
    qa = int(model.qa)
    qb = int(model.qb)
    eval_scale = int(model.eval_scale)
    scale_out_b = float(qa * qa * qb)
    scale_l_b = scale_out_b / 512.0

    with torch.no_grad():
        eff_ft = model.effective_feature_weight().detach().cpu().numpy().astype(np.float64)
        hb = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
        skip_w = (model.skip_base + model.skip_delta).detach().cpu().numpy().astype(np.float64)
        out_b = model.out_bias.detach().cpu().numpy().astype(np.float64)

        ft_q = np.clip(np.rint(eff_ft * qa), -32767, 32767).astype(np.int64)
        hb_q = np.clip(np.rint(hb * qa), INT32_MIN, INT32_MAX).astype(np.int64)
        skip_q = np.clip(np.rint(skip_w * qb), -127, 127).astype(np.int64)
        out_b_q = np.clip(np.rint(out_b * scale_out_b), INT32_MIN, INT32_MAX).astype(np.int64)

        max_ft = int(np.max(np.abs(ft_q))) if ft_q.size else 0
        max_hb = int(np.max(np.abs(hb_q))) if hb_q.size else 0
        int16_safe = (max_ft * INT16_MAX_DELTA_TERMS + max_hb) <= 32767

        result: dict[str, Any] = {
            "version": model.version,
            "feature_set": model.feature_set,
            "input_units": model.input_units,
            "hidden_units": model.hidden_units,
            "l1_units": model.l1_units,
            "l2_units": model.l2_units,
            "qa": qa,
            "qb": qb,
            "eval_scale": eval_scale,
            "feature_weights": ft_q,
            "hidden_bias": hb_q,
            "bottleneck_weights": skip_q,
            "bottleneck_bias": out_b_q,
            "int16_accumulator_safe": int16_safe,
            "saturation": {
                "feature": float(np.mean(np.abs(ft_q) >= 32767)),
                "skip": float(np.mean(np.abs(skip_q) >= 127)),
            },
        }

        if model.has_l1:
            l1_w = (model.l1_base + model.l1_delta).detach().cpu().numpy().astype(np.float64)
            l1_b = (model.l1_bias_base + model.l1_bias_delta).detach().cpu().numpy().astype(np.float64)
            res1_w = (model.res1_base + model.res1_delta).detach().cpu().numpy().astype(np.float64)
            l1_q = np.clip(np.rint(l1_w * qb), -127, 127).astype(np.int64)
            l1_b_q = np.clip(np.rint(l1_b * scale_l_b), INT32_MIN, INT32_MAX).astype(np.int64)
            res1_q = np.clip(np.rint(res1_w * qb), -32767, 32767).astype(np.int64)
            result["l1_weights"] = l1_q
            result["l1_bias"] = l1_b_q
            result["res_out_weights"] = res1_q
            result["saturation"]["l1"] = float(np.mean(np.abs(l1_q) >= 127))
            result["saturation"]["res1"] = float(np.mean(np.abs(res1_q) >= 32767))

        if model.has_l2:
            l2_w = (model.l2_base + model.l2_delta).detach().cpu().numpy().astype(np.float64)
            l2_b = (model.l2_bias_base + model.l2_bias_delta).detach().cpu().numpy().astype(np.float64)
            res2_w = (model.res2_base + model.res2_delta).detach().cpu().numpy().astype(np.float64)
            l2_q = np.clip(np.rint(l2_w * qb), -127, 127).astype(np.int64)
            l2_b_q = np.clip(np.rint(l2_b * scale_l_b), INT32_MIN, INT32_MAX).astype(np.int64)
            res2_q = np.clip(np.rint(res2_w * qb), -32767, 32767).astype(np.int64)
            result["l2_weights"] = l2_q
            result["l2_bias"] = l2_b_q
            result["res2_out_weights"] = res2_q
            result["saturation"]["l2"] = float(np.mean(np.abs(l2_q) >= 127))
            result["saturation"]["res2"] = float(np.mean(np.abs(res2_q) >= 32767))

        if model.has_psqt:
            eff_psqt = model.effective_psqt_weight().detach().cpu().numpy().astype(np.float64)
            psqt_q = np.clip(
                np.rint(eff_psqt * float(eval_scale * PSQT_QUANT_SCALE)), -32767, 32767
            ).astype(np.int64)
            result["psqt_weights"] = psqt_q
            result["saturation"]["psqt"] = float(np.mean(np.abs(psqt_q) >= 32767))

    return result


def pack_hm_container(params: dict[str, Any]) -> tuple[bytes, str]:
    """Serialize quantized HalfKA-HM parameters to a verified KOI-NNUE v9..v14 container."""
    version = int(params["version"])
    input_units = int(params["input_units"])
    hidden_units = int(params["hidden_units"])
    l1_units = int(params["l1_units"])
    l2_units = int(params["l2_units"])
    qa = int(params["qa"])
    qb = int(params["qb"])
    eval_scale = int(params["eval_scale"])
    feature_set_bytes = str(params["feature_set"]).encode("ascii")

    if version == 9:
        layer3 = 1
    elif version == 10:
        layer3 = l1_units
    else:
        layer3 = (l2_units << 16) | (l1_units & 0xFFFF)

    parts = [
        params["feature_weights"].astype("<i2").reshape(-1).tobytes(),
        params["hidden_bias"].astype("<i4").reshape(-1).tobytes(),
        params["bottleneck_weights"].astype("<i1").reshape(-1).tobytes(),
        params["bottleneck_bias"].astype("<i4").reshape(-1).tobytes(),
    ]
    if version >= 10:
        parts.extend(
            [
                params["l1_weights"].astype("<i1").reshape(-1).tobytes(),
                params["l1_bias"].astype("<i4").reshape(-1).tobytes(),
                params["res_out_weights"].astype("<i2").reshape(-1).tobytes(),
            ]
        )
    if version >= 11:
        parts.extend(
            [
                params["l2_weights"].astype("<i1").reshape(-1).tobytes(),
                params["l2_bias"].astype("<i4").reshape(-1).tobytes(),
                params["res2_out_weights"].astype("<i2").reshape(-1).tobytes(),
            ]
        )
    if version == 13:
        parts.append(params["psqt_weights"].astype("<i2").reshape(-1).tobytes())

    payload = b"".join(parts)
    payload_digest = hashlib.sha256(payload).digest()
    header = struct.pack(
        "<8sIIIIIBBHHHQ",
        MAGIC,
        version,
        input_units,
        hidden_units,
        OUTPUT_BUCKETS,
        layer3,
        qa,
        qb,
        eval_scale,
        len(QUANTIZATION),
        len(feature_set_bytes),
        len(payload),
    )
    container = header + payload_digest + QUANTIZATION + feature_set_bytes + payload
    return container, payload_digest.hex()


def load_hm_nnue_params(path: pathlib.Path) -> dict[str, Any]:
    """Read and checksum-verify a v9..v14 ``.nnue`` container into quantized numpy arrays."""
    data = path.read_bytes()
    if len(data) < 76 or data[:8] != MAGIC:
        raise HmTrainerError(f"{path} is not a valid KOI-NNUE container")
    (
        _magic,
        version,
        input_units,
        hidden_units,
        output_buckets,
        layer3,
        qa,
        qb,
        eval_scale,
        q_len,
        f_len,
        payload_len,
    ) = struct.unpack_from("<8sIIIIIBBHHHQ", data, 0)
    if version not in SUPPORTED_VERSIONS:
        raise HmTrainerError(f"{path} has version {version}; expected one of {SUPPORTED_VERSIONS}")
    if output_buckets != OUTPUT_BUCKETS:
        raise HmTrainerError(f"{path} has {output_buckets} output buckets; expected {OUTPUT_BUCKETS}")
    expected_digest = data[44:76]
    offset = 76
    quant_str = data[offset : offset + q_len].decode("ascii", "replace")
    offset += q_len
    fset_str = data[offset : offset + f_len].decode("ascii", "replace")
    offset += f_len
    payload = data[offset : offset + payload_len]
    if len(payload) != payload_len or offset + payload_len != len(data):
        raise HmTrainerError(f"{path} payload length does not match container size")
    if hashlib.sha256(payload).digest() != expected_digest:
        raise HmTrainerError(f"{path} payload SHA-256 checksum mismatch")
    if quant_str != QUANTIZATION.decode():
        raise HmTrainerError(f"{path} has unsupported quantization {quant_str!r}")

    is_pairwise = version == 12
    head_in = hidden_units if is_pairwise else (2 * hidden_units)
    l1_units = (layer3 & 0xFFFF) if version >= 11 else (layer3 if version == 10 else 0)
    l2_units = ((layer3 >> 16) & 0xFFFF) if version >= 11 else 0

    pos = 0

    def take(dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        count = 1
        for d in shape:
            count *= d
        arr = np.frombuffer(payload, dtype=dtype, count=count, offset=pos).reshape(shape).astype(np.int64)
        pos += count * np.dtype(dtype).itemsize
        return arr

    out: dict[str, Any] = {
        "version": int(version),
        "feature_set": fset_str,
        "input_units": int(input_units),
        "hidden_units": int(hidden_units),
        "l1_units": int(l1_units),
        "l2_units": int(l2_units),
        "qa": int(qa),
        "qb": int(qb),
        "eval_scale": int(eval_scale),
        "feature_weights": take("<i2", (input_units, hidden_units)),
        "hidden_bias": take("<i4", (hidden_units,)),
        "bottleneck_weights": take("<i1", (OUTPUT_BUCKETS, head_in)),
        "bottleneck_bias": take("<i4", (OUTPUT_BUCKETS,)),
    }
    if version >= 10:
        out["l1_weights"] = take("<i1", (OUTPUT_BUCKETS, l1_units, head_in))
        out["l1_bias"] = take("<i4", (OUTPUT_BUCKETS, l1_units))
        out["res_out_weights"] = take("<i2", (OUTPUT_BUCKETS, l1_units))
    if version >= 11:
        out["l2_weights"] = take("<i1", (OUTPUT_BUCKETS, l2_units, 2 * l1_units))
        out["l2_bias"] = take("<i4", (OUTPUT_BUCKETS, l2_units))
        out["res2_out_weights"] = take("<i2", (OUTPUT_BUCKETS, l2_units))
    if version == 13:
        out["psqt_weights"] = take("<i2", (input_units, OUTPUT_BUCKETS))
    if pos != payload_len:
        raise HmTrainerError(f"{path} has {payload_len - pos} trailing payload bytes")
    return out


def warm_start_from_nnue(model: "KoiHalfkaHmNet", path: pathlib.Path) -> None:
    """Warm-start ``model`` from an existing v9..v14 container (supports HM10->HM32 & v9->v10->v11->v13)."""
    if torch is None:
        raise HmTrainerError("PyTorch is required for warm_start_from_nnue")
    src = load_hm_nnue_params(path)
    if src["hidden_units"] != model.hidden_units:
        raise HmTrainerError(
            f"{path} hidden_units={src['hidden_units']} != model hidden_units={model.hidden_units}"
        )
    if (src["version"] == 12) != model.is_pairwise:
        raise HmTrainerError(f"cannot warm-start between pairwise v12 and SCReLU v{model.version}")
    qa = float(src["qa"])
    qb = float(src["qb"])
    scale_out_b = float(src["qa"] * src["qa"] * src["qb"])
    scale_l_b = scale_out_b / 512.0

    src_ft = src["feature_weights"].astype(np.float32) / qa
    if src["input_units"] == model.input_units:
        dst_ft = src_ft
    elif src["input_units"] == hm_dataset.HM10_INPUT_UNITS and model.input_units == hm_dataset.HM32_INPUT_UNITS:
        # Exact zero-cp-diff HM10 -> HM32 expansion via HM32_TO_HM10_BUCKET.
        dst_ft = np.empty((hm_dataset.HM32_INPUT_UNITS, model.hidden_units), dtype=np.float32)
        for b32, b10 in enumerate(hm_dataset.HM32_TO_HM10_BUCKET):
            dst_ft[b32 * 768 : (b32 + 1) * 768] = src_ft[b10 * 768 : (b10 + 1) * 768]
    else:
        raise HmTrainerError(
            f"incompatible input_units {src['input_units']} -> {model.input_units}"
        )

    with torch.no_grad():
        model.feature.copy_(torch.from_numpy(dst_ft))
        model.factorizer.zero_()
        model.hidden_bias.copy_(torch.from_numpy((src["hidden_bias"].astype(np.float32) / qa)))

        skip_f = src["bottleneck_weights"].astype(np.float32) / qb
        skip_mean = skip_f.mean(axis=0, keepdims=True)
        model.skip_base.copy_(torch.from_numpy(skip_mean))
        model.skip_delta.copy_(torch.from_numpy(skip_f - skip_mean))
        model.out_bias.copy_(torch.from_numpy(src["bottleneck_bias"].astype(np.float32) / scale_out_b))

        if model.has_l1 and src["l1_units"] > 0:
            if src["l1_units"] != model.l1_units:
                raise HmTrainerError(f"{path} l1_units={src['l1_units']} != {model.l1_units}")
            l1_f = src["l1_weights"].astype(np.float32) / qb
            l1_m = l1_f.mean(axis=0, keepdims=True)
            model.l1_base.copy_(torch.from_numpy(l1_m))
            model.l1_delta.copy_(torch.from_numpy(l1_f - l1_m))
            l1b_f = src["l1_bias"].astype(np.float32) / scale_l_b
            l1b_m = l1b_f.mean(axis=0, keepdims=True)
            model.l1_bias_base.copy_(torch.from_numpy(l1b_m))
            model.l1_bias_delta.copy_(torch.from_numpy(l1b_f - l1b_m))
            res1_f = src["res_out_weights"].astype(np.float32) / qb
            res1_m = res1_f.mean(axis=0, keepdims=True)
            model.res1_base.copy_(torch.from_numpy(res1_m))
            model.res1_delta.copy_(torch.from_numpy(res1_f - res1_m))
        elif model.has_l1:
            # Upgrading v9 -> v10/v11/v13: zero residual output weights for exact identity start.
            model.res1_base.zero_()
            model.res1_delta.zero_()

        if model.has_l2 and src["l2_units"] > 0:
            if src["l2_units"] != model.l2_units:
                raise HmTrainerError(f"{path} l2_units={src['l2_units']} != {model.l2_units}")
            l2_f = src["l2_weights"].astype(np.float32) / qb
            l2_m = l2_f.mean(axis=0, keepdims=True)
            model.l2_base.copy_(torch.from_numpy(l2_m))
            model.l2_delta.copy_(torch.from_numpy(l2_f - l2_m))
            l2b_f = src["l2_bias"].astype(np.float32) / scale_l_b
            l2b_m = l2b_f.mean(axis=0, keepdims=True)
            model.l2_bias_base.copy_(torch.from_numpy(l2b_m))
            model.l2_bias_delta.copy_(torch.from_numpy(l2b_f - l2b_m))
            res2_f = src["res2_out_weights"].astype(np.float32) / qb
            res2_m = res2_f.mean(axis=0, keepdims=True)
            model.res2_base.copy_(torch.from_numpy(res2_m))
            model.res2_delta.copy_(torch.from_numpy(res2_f - res2_m))
        elif model.has_l2:
            model.res2_base.zero_()
            model.res2_delta.zero_()

        if model.has_psqt:
            if "psqt_weights" in src:
                psqt_f = src["psqt_weights"].astype(np.float32) / float(src["eval_scale"] * PSQT_QUANT_SCALE)
                model.psqt.copy_(torch.from_numpy(psqt_f))
                model.psqt_factorizer.zero_()
            else:
                model.psqt.zero_()
                model.psqt_factorizer.zero_()


def integer_scores_hm(
    params: dict[str, Any],
    own_padded: np.ndarray,
    opp_padded: np.ndarray,
    buckets: np.ndarray,
) -> np.ndarray:
    """Bit-exact NumPy integer evaluator matching C++ ``finish_inference_v9/v10`` (0 cp diff)."""
    version = int(params["version"])
    input_units = int(params["input_units"])
    hidden_units = int(params["hidden_units"])
    qa = int(params["qa"])
    qb = int(params["qb"])
    eval_scale = int(params["eval_scale"])
    is_pairwise = version == 12
    denom_out = qa * qa * qb
    denom_l1 = qa * qb
    n_rows = int(buckets.size)
    if n_rows == 0:
        return np.empty(0, dtype=np.int64)

    ft_w = np.asarray(params["feature_weights"], dtype=np.int64).reshape(input_units, hidden_units)
    ft_padded = np.vstack([ft_w, np.zeros((1, hidden_units), dtype=np.int64)])
    hb = np.asarray(params["hidden_bias"], dtype=np.int64)
    skip_w = np.asarray(params["bottleneck_weights"], dtype=np.int64)
    out_b = np.asarray(params["bottleneck_bias"], dtype=np.int64)

    own_idx = np.clip(np.asarray(own_padded, dtype=np.int64), 0, input_units)
    opp_idx = np.clip(np.asarray(opp_padded, dtype=np.int64), 0, input_units)
    bkt = np.asarray(buckets, dtype=np.int64)

    out_scores = np.empty(n_rows, dtype=np.int64)
    # Chunk to cap temporary (chunk, 32, H) buffer size.
    chunk_rows = max(64, (4 * 1024 * 1024) // max(1, hidden_units * 32))
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        o_i = own_idx[start:end]
        p_i = opp_idx[start:end]
        b_i = bkt[start:end]

        own_sums = hb + ft_padded[o_i].sum(axis=1)
        opp_sums = hb + ft_padded[p_i].sum(axis=1)
        own_a = np.clip(own_sums, 0, qa)
        opp_a = np.clip(opp_sums, 0, qa)

        if is_pairwise:
            half = hidden_units // 2
            x_prod = np.concatenate(
                [own_a[:, :half] * own_a[:, half:], opp_a[:, :half] * opp_a[:, half:]], axis=1
            )
        else:
            x_prod = np.concatenate([own_a * own_a, opp_a * opp_a], axis=1)

        skip_dot = (x_prod * skip_w[b_i]).sum(axis=1)
        res_dot = np.zeros(end - start, dtype=np.int64)

        if version >= 10:
            x_q = x_prod >> 9
            l1_w = np.asarray(params["l1_weights"], dtype=np.int64)
            l1_b = np.asarray(params["l1_bias"], dtype=np.int64)
            res1_w = np.asarray(params["res_out_weights"], dtype=np.int64)
            # Group by bucket for fast dense matmul per bucket.
            l1_units = int(params["l1_units"])
            c1 = np.zeros((end - start, l1_units), dtype=np.int64)
            for b in range(OUTPUT_BUCKETS):
                sel = np.flatnonzero(b_i == b)
                if sel.size == 0:
                    continue
                acc = x_q[sel] @ l1_w[b].T + l1_b[b]
                pos = np.maximum(acc, 0)
                c_b = np.minimum((pos * 512) // denom_l1, qa)
                c1[sel] = c_b
                res_dot[sel] += ((c_b * c_b) * res1_w[b]).sum(axis=1)
                if version >= 11:
                    l2_w = np.asarray(params["l2_weights"], dtype=np.int64)
                    l2_b = np.asarray(params["l2_bias"], dtype=np.int64)
                    res2_w = np.asarray(params["res2_out_weights"], dtype=np.int64)
                    l2_in = np.concatenate([(c_b * c_b) >> 9, (c_b * qa) >> 9], axis=1)
                    acc2 = l2_in @ l2_w[b].T + l2_b[b]
                    pos2 = np.maximum(acc2, 0)
                    c2_b = np.minimum((pos2 * 512) // denom_l1, qa)
                    res_dot[sel] += ((c2_b * c2_b) * res2_w[b]).sum(axis=1)

        total = out_b[b_i] + skip_dot + res_dot
        nn_score = np.clip(_c_div(total * eval_scale, denom_out), -MAX_SCORE_CP, MAX_SCORE_CP)

        if version == 13:
            psqt_w = np.asarray(params["psqt_weights"], dtype=np.int64).reshape(input_units, OUTPUT_BUCKETS)
            psqt_pad = np.vstack([psqt_w, np.zeros((1, OUTPUT_BUCKETS), dtype=np.int64)])
            own_p = psqt_pad[o_i].sum(axis=1)[np.arange(end - start), b_i]
            opp_p = psqt_pad[p_i].sum(axis=1)[np.arange(end - start), b_i]
            psqt_cp = _c_div(own_p - opp_p, 2 * PSQT_QUANT_SCALE)
            nn_score = np.clip(nn_score + psqt_cp, -MAX_SCORE_CP, MAX_SCORE_CP)

        out_scores[start:end] = nn_score
    return out_scores


# ---------------------------------------------------------------------------
# Async Double-Buffered Mmap Block Loader & Unified-Memory Batcher
# ---------------------------------------------------------------------------


class _HmDataStreamer:
    """Streams batches from ``MmapHmDataset`` via MPS unified-memory staging or async prefetch."""

    def __init__(
        self,
        dataset: hm_dataset.MmapHmDataset,
        order: np.ndarray,
        *,
        device: "torch.device",
        device_cache_mb: int = 1536,
        block_rows: int = 1_048_576,
    ) -> None:
        self.dataset = dataset
        self.order = np.asarray(order, dtype=np.int64)
        self.device = device
        self.block_rows = max(1, int(block_rows))
        self.resident = False
        self._own = None
        self._opp = None
        self._bkt = None
        self._scr = None
        self._res = None

        row_bytes = (dataset.max_active * 4 * 2) + 4 + 4 + (4 if dataset.has_results else 0)
        est_bytes = int(self.order.size) * row_bytes
        if device.type in ("mps", "cuda") and device_cache_mb > 0 and est_bytes <= device_cache_mb * 1024 * 1024:
            own_b, opp_b, bkt_b, scr_b, res_b = dataset.read_block(self.order)
            self._own = torch.from_numpy(own_b).to(device)
            self._opp = torch.from_numpy(opp_b).to(device)
            self._bkt = torch.from_numpy(bkt_b).to(device)
            self._scr = torch.from_numpy(scr_b).to(device)
            self._res = torch.from_numpy(res_b).to(device) if res_b is not None else None
            self.resident = True
            log(f"staged {est_bytes / (1024.0 * 1024.0):.1f} MiB ({self.order.size} rows) on {device}")

    def iter_batches(self, batch_size: int, *, rng: np.random.Generator | None = None):
        n = int(self.order.size)
        if self.resident:
            if rng is not None:
                perm = torch.from_numpy(rng.permutation(n)).to(self.device)
                for start in range(0, n, batch_size):
                    idx = perm[start : start + batch_size]
                    yield (
                        self._own.index_select(0, idx),
                        self._opp.index_select(0, idx),
                        self._bkt.index_select(0, idx),
                        self._scr.index_select(0, idx),
                        self._res.index_select(0, idx) if self._res is not None else None,
                    )
            else:
                for start in range(0, n, batch_size):
                    end = min(n, start + batch_size)
                    yield (
                        self._own[start:end],
                        self._opp[start:end],
                        self._bkt[start:end],
                        self._scr[start:end],
                        self._res[start:end] if self._res is not None else None,
                    )
            return

        epoch_order = rng.permutation(self.order) if rng is not None else self.order
        blocks = [
            epoch_order[s : s + self.block_rows]
            for s in range(0, n, self.block_rows)
        ]
        if len(blocks) <= 1:
            for blk in blocks:
                own_b, opp_b, bkt_b, scr_b, res_b = self.dataset.read_block(blk)
                yield from self._yield_host_block(own_b, opp_b, bkt_b, scr_b, res_b, batch_size)
            return

        # Double-buffered async block prefetch: overlap mmap I/O + int32 conversion with MPS compute.
        with ThreadPoolExecutor(max_workers=1) as pool:
            next_fut = pool.submit(self.dataset.read_block, blocks[0])
            for idx in range(len(blocks)):
                own_b, opp_b, bkt_b, scr_b, res_b = next_fut.result()
                if idx + 1 < len(blocks):
                    next_fut = pool.submit(self.dataset.read_block, blocks[idx + 1])
                yield from self._yield_host_block(own_b, opp_b, bkt_b, scr_b, res_b, batch_size)

    def _yield_host_block(self, own_b, opp_b, bkt_b, scr_b, res_b, batch_size: int):
        total = int(scr_b.size)
        non_blocking = self.device.type == "cuda"
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            yield (
                torch.from_numpy(own_b[start:end]).to(self.device, non_blocking=non_blocking),
                torch.from_numpy(opp_b[start:end]).to(self.device, non_blocking=non_blocking),
                torch.from_numpy(bkt_b[start:end]).to(self.device, non_blocking=non_blocking),
                torch.from_numpy(scr_b[start:end]).to(self.device, non_blocking=non_blocking),
                (
                    torch.from_numpy(res_b[start:end]).to(self.device, non_blocking=non_blocking)
                    if res_b is not None
                    else None
                ),
            )


# ---------------------------------------------------------------------------
# Loss, Optimizer, Training Loop & Live Engine Verification
# ---------------------------------------------------------------------------


def compute_hm_loss(
    pred_units: "torch.Tensor",
    target_cp: "torch.Tensor",
    target_res: "torch.Tensor | None",
    *,
    eval_scale: float,
    wdl_scale: float,
    wdl_power: float,
    result_lambda: float,
    band_weight: float,
) -> "torch.Tensor":
    """Band-weighted WDL sigmoid loss blending search CP and optional game outcome."""
    pred_cp = pred_units.float() * eval_scale
    pred_wdl = torch.sigmoid(pred_cp / wdl_scale)
    cp_wdl = torch.sigmoid(target_cp / wdl_scale)
    if target_res is not None and result_lambda > 0.0:
        valid_res = torch.isfinite(target_res)
        safe_res = torch.where(valid_res, target_res, cp_wdl)
        eff_lam = torch.where(valid_res, float(result_lambda), 0.0)
        target_wdl = (1.0 - eff_lam) * cp_wdl + eff_lam * safe_res
    else:
        target_wdl = cp_wdl
    err = torch.abs(pred_wdl - target_wdl) ** wdl_power
    if band_weight > 0.0:
        # Upweight balanced/critical positions (|cp| <= 400).
        w = 1.0 + band_weight * torch.exp(-((target_cp / 400.0) ** 2))
        return torch.mean(err * w)
    return torch.mean(err)


def _build_adamw(params, *, lr: float, weight_decay: float, device: "torch.device"):
    kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if device.type in ("cuda", "mps") and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def _autocast_ctx(device: "torch.device", enabled: bool):
    if enabled and device.type in ("mps", "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _atomic_write_bytes(path: pathlib.Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def verify_with_engine(
    engine_path: pathlib.Path,
    net_path: pathlib.Path,
    params: dict[str, Any],
    fens: list[str],
) -> tuple[int, int]:
    """Compare Python ``integer_scores_hm`` against ``koi --nnue <net> eval <fen>``."""
    feature_set = str(params["feature_set"])
    input_units = int(params["input_units"])
    own = np.full((len(fens), hm_dataset.MAX_ACTIVE), input_units, dtype=np.int32)
    opp = np.full((len(fens), hm_dataset.MAX_ACTIVE), input_units, dtype=np.int32)
    buckets = np.empty(len(fens), dtype=np.int32)
    for idx, fen in enumerate(fens):
        enc = hm_dataset.encode_fen_hm(fen, feature_set=feature_set)
        if enc is None:
            raise HmTrainerError(f"cannot encode verification FEN: {fen}")
        o, p, b = enc
        own[idx, : len(o)] = o
        opp[idx, : len(p)] = p
        buckets[idx] = b
    py_scores = integer_scores_hm(params, own, opp, buckets)
    max_diff = 0
    run_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            run_kwargs["creationflags"] = create_no_window
    for idx, fen in enumerate(fens):
        proc = subprocess.run(
            [str(engine_path), "--nnue", str(net_path), "eval", fen],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            **run_kwargs,
        )
        if proc.returncode != 0:
            raise HmTrainerError(f"engine eval failed on {fen}: {proc.stderr.strip()}")
        match = re.search(r"(-?\d+)\s*cp", proc.stdout)
        if not match:
            raise HmTrainerError(f"could not parse cp score from engine output: {proc.stdout!r}")
        cpp_cp = int(match.group(1))
        diff = abs(int(py_scores[idx]) - cpp_cp)
        if diff > max_diff:
            max_diff = diff
    return max_diff, len(fens)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mmap-dir", type=pathlib.Path, default=None,
                        help="HalfKA-HM mmap dataset directory produced by hm_dataset.py")
    parser.add_argument("--corpus", type=pathlib.Path, default=None,
                        help="text corpus file (encoded into a temporary mmap dir automatically)")
    parser.add_argument("--net-out", type=pathlib.Path, required=True,
                        help="output quantized .nnue container path")
    parser.add_argument("--meta-out", type=pathlib.Path, default=None,
                        help="output metadata JSON path (default: <net-out>.metadata.json)")
    parser.add_argument("--float-out", type=pathlib.Path, default=None,
                        help="optional float checkpoint .pt output path")
    parser.add_argument("--float-in", type=pathlib.Path, default=None,
                        help="resume or quantize from an existing float .pt checkpoint")
    parser.add_argument("--init-nnue", type=pathlib.Path, default=None,
                        help="warm-start from an existing v9..v14 .nnue container")
    parser.add_argument("--version", type=int, choices=SUPPORTED_VERSIONS, default=11)
    parser.add_argument("--hidden-units", type=int, default=256)
    parser.add_argument("--l1-units", type=int, default=16)
    parser.add_argument("--l2-units", type=int, default=32)
    parser.add_argument("--qa", type=int, default=DEFAULT_QA)
    parser.add_argument("--qb", type=int, default=DEFAULT_QB)
    parser.add_argument("--eval-scale", type=int, default=DEFAULT_EVAL_SCALE)
    parser.add_argument("--rows", type=int, default=0, help="0 = use all rows")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--wdl-scale", type=float, default=400.0)
    parser.add_argument("--wdl-power", type=float, default=2.5)
    parser.add_argument("--result-lambda", type=float, default=0.25,
                        help="blend weight on game result when results.bin is present (0..1)")
    parser.add_argument("--band-weight", type=float, default=0.0,
                        help="extra weight on balanced positions |cp| <= 400 (0 = uniform)")
    parser.add_argument("--swa-top-k", type=int, default=1,
                        help="average top-K validation checkpoints before export (1 = best only)")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--amp", action="store_true",
                        help="enable bfloat16 autocast on MPS/CUDA with fp32 master weights")
    parser.add_argument("--device-cache-mb", type=int, default=1536,
                        help="max MiB of dataset tensors staged on MPS/CUDA memory (0 = stream)")
    parser.add_argument("--block-rows", type=int, default=1_048_576,
                        help="rows per double-buffered async mmap block when streaming")
    parser.add_argument("--verify-engine", type=pathlib.Path, default=None,
                        help="optional path to koi binary for 0-cp-diff post-export verification")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.mmap_dir is None and args.corpus is None:
        raise HmTrainerError("either --mmap-dir or --corpus is required")
    if args.mmap_dir is not None and args.corpus is not None:
        raise HmTrainerError("pass only one of --mmap-dir or --corpus")
    if args.rows < 0:
        raise HmTrainerError("--rows must be >= 0")
    if args.epochs < 0:
        raise HmTrainerError("--epochs must be >= 0")
    if args.batch_size < 1:
        raise HmTrainerError("--batch-size must be >= 1")
    if args.threads < 1:
        raise HmTrainerError("--threads must be >= 1")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise HmTrainerError("--learning-rate must be finite and > 0")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        raise HmTrainerError("--weight-decay must be finite and >= 0")
    if not math.isfinite(args.val_fraction) or not (0.0 < args.val_fraction < 1.0):
        raise HmTrainerError("--val-fraction must be finite and strictly between 0 and 1")
    if not math.isfinite(args.wdl_scale) or args.wdl_scale <= 0.0:
        raise HmTrainerError("--wdl-scale must be finite and > 0")
    if not math.isfinite(args.wdl_power) or args.wdl_power <= 0.0:
        raise HmTrainerError("--wdl-power must be finite and > 0")
    if not math.isfinite(args.result_lambda) or not (0.0 <= args.result_lambda <= 1.0):
        raise HmTrainerError("--result-lambda must be in [0, 1]")
    if not math.isfinite(args.band_weight) or args.band_weight < 0.0:
        raise HmTrainerError("--band-weight must be finite and >= 0")
    if args.swa_top_k < 1:
        raise HmTrainerError("--swa-top-k must be >= 1")
    if args.device_cache_mb < 0:
        raise HmTrainerError("--device-cache-mb must be >= 0")
    if args.block_rows < 1:
        raise HmTrainerError("--block-rows must be >= 1")
    if args.net_out.exists() and not args.net_out.is_file():
        raise HmTrainerError(f"--net-out is not a regular file: {args.net_out}")
    meta_out = args.meta_out or args.net_out.with_suffix(".metadata.json")
    if meta_out.exists() and not meta_out.is_file():
        raise HmTrainerError(f"--meta-out is not a regular file: {meta_out}")
    if _same_path(args.net_out, meta_out):
        raise HmTrainerError("--net-out and --meta-out must differ")
    if args.float_out is not None:
        if args.float_out.exists() and not args.float_out.is_file():
            raise HmTrainerError(f"--float-out is not a regular file: {args.float_out}")
        if _same_path(args.float_out, args.net_out) or _same_path(args.float_out, meta_out):
            raise HmTrainerError("--float-out must differ from --net-out and --meta-out")
    if args.float_in is not None and not args.float_in.is_file():
        raise HmTrainerError(f"--float-in not found: {args.float_in}")
    if args.init_nnue is not None and not args.init_nnue.is_file():
        raise HmTrainerError(f"--init-nnue not found: {args.init_nnue}")
    if args.verify_engine is not None and not args.verify_engine.is_file():
        raise HmTrainerError(f"--verify-engine not found: {args.verify_engine}")


def _average_states(states: list[dict[str, "torch.Tensor"]]) -> dict[str, "torch.Tensor"]:
    if len(states) == 1:
        return states[0]
    averaged: dict[str, "torch.Tensor"] = {}
    for key in states[0]:
        stacked = torch.stack([s[key].float() for s in states], dim=0)
        averaged[key] = stacked.mean(dim=0).to(states[0][key].dtype)
    return averaged


def _lr_for_epoch(epoch: int, total_epochs: int, warmup_epochs: int, min_lr_ratio: float) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return float(epoch) / float(warmup_epochs)
    if total_epochs <= warmup_epochs:
        return 1.0
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _train_and_export(args: argparse.Namespace, mmap_dir: pathlib.Path) -> int:
    device = resolve_device(args.device)
    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    log(f"hm trainer device {device} (torch {torch.__version__}, version v{args.version}, amp={args.amp})")

    expected_fset = version_feature_set(args.version)
    with hm_dataset.MmapHmDataset(mmap_dir, limit=args.rows) as ds:
        if ds.feature_set != expected_fset:
            raise HmTrainerError(
                f"dataset feature_set {ds.feature_set!r} does not match v{args.version} ({expected_fset!r})"
            )
        if ds.rows < 2:
            raise HmTrainerError("at least 2 rows are required for train/val split")

        order = rng.permutation(ds.rows)
        val_count = min(ds.rows - 1, max(1, int(ds.rows * args.val_fraction)))
        val_order = order[:val_count]
        train_order = order[val_count:]

        model = KoiHalfkaHmNet(
            version=args.version,
            hidden_units=args.hidden_units,
            l1_units=args.l1_units,
            l2_units=args.l2_units,
            qa=args.qa,
            qb=args.qb,
            eval_scale=args.eval_scale,
        )
        if args.init_nnue is not None:
            warm_start_from_nnue(model, args.init_nnue)
            log(f"warm-started v{args.version} from {args.init_nnue}")
        if args.float_in is not None:
            model.load_state_dict(torch.load(args.float_in, map_location="cpu"))
            log(f"loaded float checkpoint from {args.float_in}")

        model.to(device)
        train_stream = _HmDataStreamer(
            ds, train_order, device=device,
            device_cache_mb=args.device_cache_mb, block_rows=args.block_rows,
        )
        val_stream = _HmDataStreamer(
            ds, val_order, device=device,
            device_cache_mb=max(64, args.device_cache_mb // 4) if args.device_cache_mb > 0 else 0,
            block_rows=args.block_rows,
        )

        optimizer = _build_adamw(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, device=device
        )
        top_checkpoints: list[tuple[float, int, dict[str, "torch.Tensor"]]] = []

        def _evaluate_val() -> tuple[float, float]:
            model.eval()
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            mae_sum = torch.zeros((), dtype=torch.float32, device=device)
            count = 0
            with torch.no_grad():
                for own_b, opp_b, bkt_b, scr_b, res_b in val_stream.iter_batches(args.batch_size):
                    with _autocast_ctx(device, args.amp):
                        pred = model(own_b, opp_b, bkt_b)
                    loss_v = compute_hm_loss(
                        pred, scr_b, res_b,
                        eval_scale=float(args.eval_scale),
                        wdl_scale=args.wdl_scale,
                        wdl_power=args.wdl_power,
                        result_lambda=args.result_lambda,
                        band_weight=args.band_weight,
                    )
                    n_b = int(own_b.shape[0])
                    loss_sum = loss_sum + loss_v.detach().to(torch.float32) * float(n_b)
                    mae_sum = mae_sum + torch.abs(pred.float() * float(args.eval_scale) - scr_b).sum()
                    count += n_b
            return float(loss_sum.item()) / max(1, count), float(mae_sum.item()) / max(1, count)

        for epoch in range(1, args.epochs + 1):
            lr_mult = _lr_for_epoch(epoch, args.epochs, args.warmup_epochs, args.min_lr_ratio)
            cur_lr = args.learning_rate * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            model.train()
            t0 = time.perf_counter()
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            seen = 0
            for own_b, opp_b, bkt_b, scr_b, res_b in train_stream.iter_batches(args.batch_size, rng=rng):
                optimizer.zero_grad(set_to_none=True)
                with _autocast_ctx(device, args.amp):
                    pred = model(own_b, opp_b, bkt_b)
                loss = compute_hm_loss(
                    pred, scr_b, res_b,
                    eval_scale=float(args.eval_scale),
                    wdl_scale=args.wdl_scale,
                    wdl_power=args.wdl_power,
                    result_lambda=args.result_lambda,
                    band_weight=args.band_weight,
                )
                loss.backward()
                optimizer.step()
                model.project_quant_bounds_()
                n_b = int(own_b.shape[0])
                loss_acc = loss_acc + loss.detach().to(torch.float32) * float(n_b)
                seen += n_b

            train_loss = float(loss_acc.item()) / max(1, seen)
            val_loss, val_mae = _evaluate_val()
            elapsed = time.perf_counter() - t0
            pos_s = int(seen / max(elapsed, 1e-6))
            log(
                f"epoch {epoch}/{args.epochs} lr {cur_lr:.6f} train_loss {train_loss:.6f} "
                f"val_loss {val_loss:.6f} val_mae_cp {val_mae:.2f} time {elapsed:.2f}s pos_s {pos_s}"
            )
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_checkpoints.append((val_loss, epoch, state_cpu))
            top_checkpoints.sort(key=lambda item: item[0])
            del top_checkpoints[args.swa_top_k :]

        _sync_device(device)
        model.to("cpu")
        _empty_device_cache(device)

        if top_checkpoints:
            swa_states = [item[2] for item in top_checkpoints]
            model.load_state_dict(_average_states(swa_states))
            epochs_used = [item[1] for item in top_checkpoints]
            log(f"selected SWA checkpoint across epochs {epochs_used} (best val_loss {top_checkpoints[0][0]:.6f})")

        if args.float_out is not None:
            args.float_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.float_out)
            log(f"saved float checkpoint to {args.float_out}")

        q_params = quantize_hm(model)
        container, payload_hash = pack_hm_container(q_params)

        # Measure integer round-trip MAE on validation sample (capped at 4096 rows for speed).
        eval_order = val_order[: min(val_order.size, 4096)]
        ev_own, ev_opp, ev_bkt, ev_scr, _ = ds.read_block(eval_order)
        int_preds = integer_scores_hm(q_params, ev_own, ev_opp, ev_bkt)
        int_mae = float(np.mean(np.abs(int_preds.astype(np.float64) - ev_scr.astype(np.float64))))
        with torch.no_grad():
            float_preds = (
                model(
                    torch.from_numpy(ev_own),
                    torch.from_numpy(ev_opp),
                    torch.from_numpy(ev_bkt),
                ).numpy()
                * float(args.eval_scale)
            )
        float_mae = float(np.mean(np.abs(float_preds - ev_scr.astype(np.float64))))
        quant_diff_mae = float(np.mean(np.abs(int_preds.astype(np.float64) - float_preds)))

        _atomic_write_bytes(args.net_out, container)

        engine_parity_max_diff = None
        if args.verify_engine is not None:
            probe_fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
                "8/5pk1/6p1/3P4/8/2K5/8/8 w - - 0 42",
            ]
            engine_parity_max_diff, n_checked = verify_with_engine(
                args.verify_engine, args.net_out, q_params, probe_fens
            )
            log(f"engine parity check ({n_checked} FENs): max_cp_diff={engine_parity_max_diff}")
            if engine_parity_max_diff != 0:
                raise HmTrainerError(
                    f"C++ engine parity mismatch: max_cp_diff={engine_parity_max_diff}"
                )

        meta_out = args.meta_out or args.net_out.with_suffix(".metadata.json")
        metadata = {
            "schema": "koi-nnue-hm-metadata-v1",
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "format_version": args.version,
            "feature_set": expected_fset,
            "quantization": QUANTIZATION.decode(),
            "architecture": {
                "input": model.input_units,
                "hidden": model.hidden_units,
                "output_buckets": OUTPUT_BUCKETS,
                "l1": model.l1_units,
                "l2": model.l2_units,
                "pairwise": model.is_pairwise,
                "psqt": model.has_psqt,
            },
            "qa": args.qa,
            "qb": args.qb,
            "eval_scale": args.eval_scale,
            "int16_accumulator_safe": bool(q_params["int16_accumulator_safe"]),
            "saturation": q_params["saturation"],
            "rows_used": int(ds.rows),
            "val_rows": int(val_order.size),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "seed": int(args.seed),
            "val_float_mae_cp": float_mae,
            "val_integer_mae_cp": int_mae,
            "quantization_gap_mae_cp": quant_diff_mae,
            "engine_parity_max_cp_diff": engine_parity_max_diff,
            "payload_sha256": payload_hash,
            "network_sha256": hashlib.sha256(container).hexdigest(),
            "command": " ".join(sys.argv),
        }
        _atomic_write_bytes(
            meta_out, (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
        )
        log(
            f"wrote {args.net_out} ({len(container)} bytes, int16_safe={q_params['int16_accumulator_safe']}, "
            f"val_int_mae={int_mae:.2f} cp, quant_gap={quant_diff_mae:.2f} cp) and {meta_out}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        if args.corpus is not None:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp_dir:
                mmap_dir = pathlib.Path(tmp_dir)
                hm_dataset.build_mmap_dataset(
                    [args.corpus],
                    mmap_dir,
                    feature_set=version_feature_set(args.version),
                    limit=args.rows,
                )
                return _train_and_export(args, mmap_dir)
        return _train_and_export(args, args.mmap_dir)
    except (HmTrainerError, hm_dataset.HmDatasetError, OSError) as exc:
        print(f"train_nnue_hm.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
