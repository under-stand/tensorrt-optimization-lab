"""Scale-Coupled Mixed-Precision Allocation, E8M0 Inf/NaN Integrity & Sub-Byte TMA Alignment Gates.

Pure NumPy + Python stdlib verification modules directly anchored in real production GPU/compiler bugs:

1. **OCP `MXFP8` / `MXFP4` `UE8M0` `Inf/NaN -> 255` Propagation Gate** (`sglang#61513` pattern):
   - In OCP Microscaling (`E8M0`), exponent byte `255` (`0xFF`) is the dedicated `NaN` sentinel.
   - If a Triton/CUDA quantization kernel clamps `amax` or omits a non-finite check when computing the
     shared block-32 scale, an upstream `Inf`/`NaN` collapses silently to a finite exponent (`254` or `127`)
     and poisons downstream GEMMs without firing `NaN` diagnostics.
2. **Bit-Level Sub-Byte TMA Alignment Guard** (`tilelang#5510` pattern):
   - Ceiling-rounding `(elements * bits + 7) // 8` causes odd FP4 counts (`31` = `124` bits = `15.5` B,
     `127` = `508` bits = `63.5` B) to falsely pass `bytes % 16 == 0`. TMA requires exact 128-bit multiples.
3. **Fisher × `Δδ² / ΔB` Scale-Coupled Mixed-Precision Budget Allocator**:
   - Given per-layer quantization error deltas (`MXFP4 -> MXFP8 -> FP16`), Fisher curvature weights, and
     byte costs, greedily selects the Pareto-optimal per-layer precision plan maximizing weighted MSE
     reduction per extra byte within a VRAM/bandwidth budget.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

PRECISION_BITS: Dict[str, float] = {
    "mxfp4": 4.25,   # 4-bit E2M1 + 8-bit E8M0 scale per 32 elements
    "mxfp8": 8.25,   # 8-bit E4M3 + 8-bit E8M0 scale per 32 elements
    "fp16": 16.0,
}

E8M0_NAN_BYTE = np.uint8(255)


def encode_ue8m0_block_scales(
    blocks: np.ndarray,
    dtype_max: float = 448.0,
    *,
    propagate_nonfinite: bool = True,
) -> np.ndarray:
    """Compute OCP `UE8M0` scale bytes per row-block, optionally propagating `Inf/NaN` to `255`."""
    arr = np.asarray(blocks, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError("blocks must have at least 1 dimension")
    if dtype_max <= 0:
        raise ValueError("dtype_max must be > 0")

    amax = np.max(np.abs(arr), axis=-1)
    nonfinite = ~np.isfinite(amax)
    safe_amax = np.where(nonfinite, np.float32(dtype_max), amax)
    min_normal = np.float32(np.ldexp(1.0, -126))
    ratio = np.maximum(safe_amax / np.float32(dtype_max), min_normal).astype(np.float32)
    bits = ratio.view(np.uint32)
    exp_f = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    mant = (bits & np.uint32(0x7FFFFF)).astype(np.int32)
    scale_u8 = np.clip(exp_f + (mant > 0).astype(np.int32), 0, 254).astype(np.uint8)

    if propagate_nonfinite:
        scale_u8 = np.where(nonfinite, E8M0_NAN_BYTE, scale_u8).astype(np.uint8)
    return scale_u8


def check_e8m0_nonfinite_propagation() -> Dict[str, Any]:
    """Compare buggy finite-clamping vs spec-compliant `E8M0=255` propagation on `NaN`/`Inf` rows."""
    x = np.array(
        [
            [1.0, -2.0, 0.5, 4.0],
            [0.0, float("inf"), 1.0, 0.25],
            [float("nan"), 1.0, -1.0, 2.0],
            [float("-inf"), 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    buggy = encode_ue8m0_block_scales(x, dtype_max=448.0, propagate_nonfinite=False)
    fixed = encode_ue8m0_block_scales(x, dtype_max=448.0, propagate_nonfinite=True)
    return {
        "buggy_scales": [int(v) for v in buggy],
        "fixed_scales": [int(v) for v in fixed],
        "buggy_missed_nonfinite_rows": int(np.sum(buggy[1:] != 255)),
        "fixed_propagated_all_nonfinite_rows": bool(np.all(fixed[1:] == 255) and fixed[0] != 255),
    }


def is_tma_16b_aligned_rounded_bytes_buggy(num_elements: int, element_bits: int, align_bytes: int = 16) -> bool:
    """Buggy ceiling-rounded byte alignment check that misclassifies 31/127 FP4 elements."""
    rounded_bytes = (num_elements * element_bits + 7) // 8
    return (rounded_bytes % align_bytes) == 0


def is_tma_16b_aligned_exact_bits(num_elements: int, element_bits: int, align_bytes: int = 16) -> bool:
    """Exact bit-level TMA alignment check (`(elements * bits) % (align_bytes * 8) == 0`)."""
    if num_elements < 0 or element_bits <= 0 or align_bytes <= 0:
        raise ValueError("num_elements must be >= 0; element_bits and align_bytes must be > 0")
    return (num_elements * element_bits) % (align_bytes * 8) == 0


def audit_subbyte_tma_alignment(element_counts: Sequence[int] = (31, 32, 63, 64, 127, 128)) -> List[Dict[str, Any]]:
    rows = []
    for n in element_counts:
        buggy = is_tma_16b_aligned_rounded_bytes_buggy(n, 4, 16)
        exact = is_tma_16b_aligned_exact_bits(n, 4, 16)
        rows.append({
            "fp4_elements": n,
            "total_bits": n * 4,
            "exact_bytes": n * 4 / 8.0,
            "buggy_rounded_byte_check": buggy,
            "exact_bit_check": exact,
            "false_positive": buggy and not exact,
        })
    return rows


@dataclass(frozen=True)
class LayerErrorProfile:
    name: str
    num_params: int
    fisher_weight: float
    mse_mxfp4: float
    mse_mxfp8: float
    mse_fp16: float = 0.0


@dataclass(frozen=True)
class MixedPrecisionPlan:
    strategy: str
    budget_bytes: int
    used_bytes: int
    weighted_mse: float
    assignments: Dict[str, str]


def _layer_bytes(num_params: int, precision: str) -> int:
    return int(round(num_params * PRECISION_BITS[precision] / 8.0))


def _weighted_mse(layers: Sequence[LayerErrorProfile], assignments: Dict[str, str]) -> float:
    total = 0.0
    for layer in layers:
        p = assignments[layer.name]
        err = layer.mse_mxfp4 if p == "mxfp4" else (layer.mse_mxfp8 if p == "mxfp8" else layer.mse_fp16)
        total += layer.fisher_weight * err
    return total


def allocate_mixed_precision_budget(
    layers: Sequence[LayerErrorProfile],
    budget_bytes: int,
) -> Dict[str, MixedPrecisionPlan]:
    """Compare all-MXFP4, naive high-MSE-only upgrade, and Fisher-coupled `Δδ²/ΔB` greedy allocation."""
    if not layers:
        raise ValueError("layers must be non-empty")
    base_assign = {l.name: "mxfp4" for l in layers}
    base_bytes = sum(_layer_bytes(l.num_params, "mxfp4") for l in layers)
    if budget_bytes < base_bytes:
        raise ValueError(f"budget_bytes ({budget_bytes}) < minimum all-MXFP4 size ({base_bytes})")

    def _greedy(score_fn, name: str) -> MixedPrecisionPlan:
        assign = dict(base_assign)
        used = base_bytes
        while True:
            best_gain = 0.0
            best_move = None
            for l in layers:
                cur = assign[l.name]
                if cur == "mxfp4":
                    nxt, cur_mse, nxt_mse = "mxfp8", l.mse_mxfp4, l.mse_mxfp8
                elif cur == "mxfp8":
                    nxt, cur_mse, nxt_mse = "fp16", l.mse_mxfp8, l.mse_fp16
                else:
                    continue
                delta_b = _layer_bytes(l.num_params, nxt) - _layer_bytes(l.num_params, cur)
                if delta_b <= 0 or used + delta_b > budget_bytes:
                    continue
                gain = score_fn(l, cur_mse - nxt_mse, delta_b)
                if gain > best_gain:
                    best_gain = gain
                    best_move = (l.name, nxt, delta_b)
            if best_move is None:
                break
            lname, nxt, delta_b = best_move
            assign[lname] = nxt
            used += delta_b
        return MixedPrecisionPlan(
            strategy=name,
            budget_bytes=budget_bytes,
            used_bytes=used,
            weighted_mse=round(_weighted_mse(layers, assign), 6),
            assignments=assign,
        )

    all_fp4 = MixedPrecisionPlan(
        strategy="uniform_mxfp4",
        budget_bytes=budget_bytes,
        used_bytes=base_bytes,
        weighted_mse=round(_weighted_mse(layers, base_assign), 6),
        assignments=dict(base_assign),
    )
    naive_mse = _greedy(lambda _l, dm, _db: dm, "naive_unweighted_mse")
    fisher_pareto = _greedy(lambda l, dm, db: (l.fisher_weight * dm) / db, "fisher_delta_mse_per_byte")
    return {
        "uniform_mxfp4": all_fp4,
        "naive_unweighted_mse": naive_mse,
        "fisher_delta_mse_per_byte": fisher_pareto,
    }


def default_demo_layers() -> List[LayerErrorProfile]:
    return [
        LayerErrorProfile("attn_qkv_early", 2_000_000, fisher_weight=4.5, mse_mxfp4=0.018, mse_mxfp8=0.002),
        LayerErrorProfile("mlp_wo_outlier_L14", 4_000_000, fisher_weight=9.0, mse_mxfp4=0.055, mse_mxfp8=0.004),
        LayerErrorProfile("mlp_wo_mid_L10", 8_000_000, fisher_weight=1.0, mse_mxfp4=0.060, mse_mxfp8=0.005),
        LayerErrorProfile("mlp_down_late_L22", 2_000_000, fisher_weight=6.0, mse_mxfp4=0.032, mse_mxfp8=0.003),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    layers = default_demo_layers()
    base_bytes = sum(_layer_bytes(l.num_params, "mxfp4") for l in layers)
    # Budget allows upgrading ~8M params from MXFP4 -> MXFP8: naive MSE picks the single huge
    # low-Fisher layer (mlp_wo_mid_L10), whereas Fisher Δδ²/ΔB upgrades all three high-Fisher layers.
    budget = base_bytes + 4_200_000
    plans = {k: asdict(v) for k, v in allocate_mixed_precision_budget(layers, budget).items()}
    report = {
        "e8m0_nonfinite_check": check_e8m0_nonfinite_propagation(),
        "subbyte_fp4_tma_alignment": audit_subbyte_tma_alignment(),
        "mixed_precision_plans": plans,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
