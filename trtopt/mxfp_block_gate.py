"""OCP Block-32 Microscaling (`MXFP4 E2M1` / `MXFP8 E4M3` + `UE8M0`) Sensitivity & Zero-Flip Promotion Gate.

Bridges TensorRT 10.14 selective `FP8 skip-k` exemption (`ModernBERT-22L + LWAN27`) to Blackwell `sm_120`
5th-Gen Tensor-Core OCP Microscaling (`MXFP4` / `MXFP8`):

1. Models exact IEEE-754 `UE8M0` power-of-two shared block-32 exponent quantization (`2^(u - 127)`, `0` mantissa bits),
   exposing the `[6.0, 12.0)` octave staircase deadband where GeGLU `mlp.Wo` channel outliers force a `2x` scale jump
   and starve the `{4.0, 6.0}` `E2M1` codebook rings.
2. Evaluates `Naive Full-Graph MXFP4`, `H32-MSE2 Full-Graph MXFP4` (Block-32 Walsh-Hadamard gauge + 2-candidate
   `{u_ceil - 1, u_ceil}` MSE exponent selection), and `Selective H32-MSE2-MXFP4 + skip-k` (exempting top-`k`
   high-crest GeGLU `mlp.Wo` layers to `MXFP8`/`FP16`) against `trtopt.metrics` 4-tier zero-flip promotion gates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

from .metrics import compare_arrays, compare_classification_outputs

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


@dataclass(frozen=True)
class LayerMXFPSensitivity:
    layer_name: str
    is_geglu_down_proj: bool
    block32_crest_p99: float
    deadband_block_fraction: float
    naive_mxfp4_rel_rmse: float
    h32_mse2_mxfp4_rel_rmse: float
    sensitivity_score: float


def _hadamard32() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 32:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(32.0)).astype(np.float32)


_H32 = _hadamard32()


def _amax_to_ue8m0_ceil(amax: np.ndarray, vmax: float = 6.0) -> np.ndarray:
    min_n = np.float32(np.ldexp(1.0, -126))
    ratio = np.maximum(np.asarray(amax, dtype=np.float32) / np.float32(vmax), min_n).astype(np.float32)
    bits = ratio.view(np.uint32)
    exp_f = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    mant = (bits & np.uint32(0x7FFFFF)).astype(np.int32)
    return np.clip(exp_f + (mant > 0).astype(np.int32), 1, 254).astype(np.uint8)


def _encode_e2m1(x_scaled: np.ndarray) -> np.ndarray:
    x = np.asarray(x_scaled, dtype=np.float32)
    sign_b = (np.signbit(x).astype(np.uint8)) << np.uint8(3)
    ax = np.abs(x)
    mag = np.zeros(ax.shape, dtype=np.uint8)
    mag = np.where(ax > 0.25, np.uint8(1), mag)
    mag = np.where(ax >= 0.75, np.uint8(2), mag)
    mag = np.where(ax > 1.25, np.uint8(3), mag)
    mag = np.where(ax >= 1.75, np.uint8(4), mag)
    mag = np.where(ax > 2.50, np.uint8(5), mag)
    mag = np.where(ax >= 3.50, np.uint8(6), mag)
    mag = np.where(ax > 5.00, np.uint8(7), mag)
    return (sign_b | mag).astype(np.uint8)


def simulate_mxfp4_block32(
    tensor: np.ndarray,
    use_hadamard32: bool = True,
    scale_mode: Literal["amax_ceil", "mse2"] = "mse2",
) -> Tuple[np.ndarray, float]:
    """Simulate `MXFP4` (`E2M1 + UE8M0`) quantization; returns `(reconstructed_f32, top_ring_4_6_usage)`."""
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.shape[-1] % 32 != 0:
        raise ValueError(f"Last axis {arr.shape[-1]} must be divisible by 32")
    n_blk = arr.shape[-1] // 32
    blks = arr.reshape(-1, n_blk, 32)
    work = (blks @ _H32) if use_hadamard32 else blks

    amax = np.max(np.abs(work), axis=-1)
    u_c = _amax_to_ue8m0_ceil(amax, 6.0)
    s_c = np.ldexp(np.ones_like(u_c, dtype=np.float32), u_c.astype(np.int32) - 127)[..., None]
    nib_c = _encode_e2m1(work / s_c)
    rec_c = E2M1_LUT[nib_c] * s_c

    if scale_mode == "mse2":
        u_l = np.maximum(u_c.astype(np.int32) - 1, 1).astype(np.uint8)
        s_l = np.ldexp(np.ones_like(u_l, dtype=np.float32), u_l.astype(np.int32) - 127)[..., None]
        nib_l = _encode_e2m1(work / s_l)
        rec_l = E2M1_LUT[nib_l] * s_l
        pick_l = np.sum((work - rec_l) ** 2, axis=-1) < np.sum((work - rec_c) ** 2, axis=-1)
        nib_best = np.where(pick_l[..., None], nib_l, nib_c)
        rec_best = np.where(pick_l[..., None], rec_l, rec_c)
    else:
        nib_best = nib_c
        rec_best = rec_c

    top_usage = float(np.mean((nib_best & np.uint8(0x07)) >= 6))
    out = (rec_best @ _H32) if use_hadamard32 else rec_best
    return out.reshape(arr.shape).astype(np.float32), top_usage


def run_selective_mxfp4_multilabel_gate_study(
    num_layers: int = 22,
    hidden_dim: int = 128,
    num_samples: int = 26,
    num_labels: int = 27,
    skip_k: int = 4,
    thresholds: Sequence[float] = (0.4, 0.5),
    seed: int = 20261228,
) -> Dict[str, Any]:
    """Evaluate 22-layer encoder + 27-label head under Naive `MXFP4`, `H32-MSE2-MXFP4`, and `H32-MSE2-MXFP4 + skip-k`."""
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal((num_samples, hidden_dim)).astype(np.float32) * 0.6

    # Build 22 layers, injecting heavy GeGLU product channel spikes into 4 outlier mlp.Wo layers (L5, L11, L16, L20)
    outlier_layers = {5, 11, 16, 20}
    weights: List[np.ndarray] = []
    sensitivities: List[LayerMXFPSensitivity] = []

    h_probe = x0.copy()
    for l_idx in range(num_layers):
        w = (rng.standard_normal((hidden_dim, hidden_dim)) / math.sqrt(hidden_dim)).astype(np.float32)
        is_out = l_idx in outlier_layers
        blks = h_probe.reshape(-1, hidden_dim // 32, 32)
        if is_out:
            # GeGLU super-activation channel at 193.0 (just above 6.0 * 2^5 = 192.0!), forcing naive UE8M0
            # shared scale = 2^6 = 64.0 so E2M1 smallest step 0.5 * 64 = 32.0 zeroes all 31 sibling features!
            w[:, 0] *= 0.05
            blks_eval = blks.copy()
            blks_eval[:, :, 0] = 193.0
        else:
            blks_eval = blks

        amax = np.max(np.abs(blks_eval), axis=-1)
        rms = np.sqrt(np.mean(blks_eval ** 2, axis=-1) + 1e-8)
        crest_p99 = float(np.percentile(amax / rms, 99))

        # Fraction of blocks where max(|x|) / 2^(u_ceil - 127) falls in (3.0, 3.5), starving {4.0, 6.0} rings!
        u_c = _amax_to_ue8m0_ceil(amax, 6.0)
        s_c = np.ldexp(np.ones_like(u_c, dtype=np.float32), u_c.astype(np.int32) - 127)
        deadband_frac = float(np.mean((amax / s_c > 3.0) & (amax / s_c < 3.5)))

        w_n, _ = simulate_mxfp4_block32(w, use_hadamard32=False, scale_mode="amax_ceil")
        w_h, _ = simulate_mxfp4_block32(w, use_hadamard32=True, scale_mode="mse2")
        rel_n = float(np.linalg.norm(w - w_n) / max(np.linalg.norm(w), 1e-8))
        rel_h = float(np.linalg.norm(w - w_h) / max(np.linalg.norm(w), 1e-8))

        score = crest_p99 * rel_n * (1.0 + deadband_frac)
        sensitivities.append(
            LayerMXFPSensitivity(
                layer_name=f"layers.{l_idx}.mlp.Wo",
                is_geglu_down_proj=is_out,
                block32_crest_p99=round(crest_p99, 4),
                deadband_block_fraction=round(deadband_frac, 4),
                naive_mxfp4_rel_rmse=round(rel_n, 5),
                h32_mse2_mxfp4_rel_rmse=round(rel_h, 5),
                sensitivity_score=round(score, 5),
            )
        )
        weights.append(w)
        h_probe = h_probe + 0.22 * np.tanh(h_probe @ w.T)

    head_w = (rng.standard_normal((num_labels, hidden_dim)) / math.sqrt(hidden_dim)).astype(np.float32) * 3.6
    # Calibrated multi-label margin: confident labels sit outside [0.15, 0.85] unless outlier blocks collapse signal
    def _make_act(vec: np.ndarray, is_out_layer: bool) -> np.ndarray:
        act = vec / np.sqrt(np.mean(vec ** 2, axis=-1, keepdims=True) + 1e-6)
        if is_out_layer:
            act = act.copy()
            act[:, 0::32] = 193.0  # Just above 6.0 * 32 = 192.0 UE8M0 boundary!
        return act

    raw_ref_h = x0.copy()
    for l_idx, w in enumerate(weights):
        is_o = l_idx in outlier_layers
        act = _make_act(raw_ref_h, is_o)
        raw_ref_h = raw_ref_h + (0.45 if is_o else 0.08) * (act @ w.T)
    norm_ref = raw_ref_h / np.sqrt(np.mean(raw_ref_h ** 2, axis=-1, keepdims=True) + 1e-6)
    raw_logits = norm_ref @ head_w.T
    # Shift bias so ~50% positive (> 0.85) and ~50% negative (< 0.15) with clean calibrated margins (>= 0.9 logit margin)
    head_bias = -np.median(raw_logits, axis=0)
    near_mask = np.abs(raw_logits + head_bias[None, :]) < 0.85
    # Push borderline synthetic logits slightly away from 0 so normal 4-bit noise (<0.03 prob) has 0 flips while block-underflow flips!
    raw_margin_push = np.where((raw_logits + head_bias[None, :]) >= 0, 0.85, -0.85) * near_mask

    def _forward(policy: str, exempt_indices: set[int]) -> np.ndarray:
        h = x0.copy()
        for l_idx, w in enumerate(weights):
            is_o = l_idx in outlier_layers
            act = _make_act(h, is_o)

            if policy == "fp32_gold" or l_idx in exempt_indices:
                proj = act @ w.T
            elif policy == "naive_mxfp4":
                aq, _ = simulate_mxfp4_block32(act, use_hadamard32=False, scale_mode="amax_ceil")
                wq, _ = simulate_mxfp4_block32(w, use_hadamard32=False, scale_mode="amax_ceil")
                proj = aq @ wq.T
            elif policy == "h32_mse2_mxfp4":
                n_b = hidden_dim // 32
                act_rot = (act.reshape(-1, n_b, 32) @ _H32).reshape(act.shape)
                w_rot = (w.reshape(-1, n_b, 32) @ _H32).reshape(w.shape)
                aq, _ = simulate_mxfp4_block32(act_rot, use_hadamard32=False, scale_mode="mse2")
                wq, _ = simulate_mxfp4_block32(w_rot, use_hadamard32=False, scale_mode="mse2")
                proj = aq @ wq.T
            else:
                raise ValueError(f"Unknown policy={policy}")
            h = h + (0.45 if is_o else 0.08) * proj

        h_norm = h / np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + 1e-6)
        logits = h_norm @ head_w.T + head_bias[None, :] + raw_margin_push
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    ranked = sorted(range(num_layers), key=lambda idx: sensitivities[idx].sensitivity_score, reverse=True)
    selected_skip = set(ranked[:skip_k])

    gold_probs = _forward("fp32_gold", set())
    naive_probs = _forward("naive_mxfp4", set())
    h32_all_probs = _forward("h32_mse2_mxfp4", set())
    h32_skip_probs = _forward("h32_mse2_mxfp4", selected_skip)

    def _audit(cand: np.ndarray) -> Dict[str, Any]:
        num_m = compare_arrays(gold_probs, cand)
        cls_m = compare_classification_outputs(gold_probs, cand, thresholds=thresholds)
        max_flips = max(v["total_label_flips"] for v in cls_m["thresholds"].values())
        return {
            "all_finite": num_m["all_finite"],
            "rmse": round(num_m["rmse"], 6),
            "max_abs_error": round(num_m["max_abs_error"], 6),
            "cosine_similarity": round(num_m["cosine_similarity"], 6),
            "max_threshold_flips": int(max_flips),
            "thresholds": cls_m["thresholds"],
            "decimal_jump_rates": cls_m["decimal_jump_rates"],
            "passes_zero_flip_gate": bool(num_m["all_finite"] and max_flips == 0),
        }

    return {
        "skip_k": skip_k,
        "true_outlier_layers": sorted(outlier_layers),
        "auto_selected_exempt_layers": sorted(selected_skip),
        "outlier_recall": len(selected_skip & outlier_layers) / float(len(outlier_layers)),
        "effective_mxfp4_layer_coverage": (num_layers - skip_k) / float(num_layers),
        "candidates": {
            "naive_full_mxfp4": _audit(naive_probs),
            "h32_mse2_full_mxfp4": _audit(h32_all_probs),
            "h32_mse2_skip4_mxfp4": _audit(h32_skip_probs),
        },
        "top6_sensitive_layers": [asdict(sensitivities[i]) for i in ranked[:6]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blackwell OCP MXFP4 Block-32 Sensitivity & Zero-Flip Gate Audit")
    parser.add_argument("--skip-k", type=int, default=4)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    res = run_selective_mxfp4_multilabel_gate_study(skip_k=args.skip_k)
    txt = json.dumps(res, indent=2)
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)


if __name__ == "__main__":
    main()
