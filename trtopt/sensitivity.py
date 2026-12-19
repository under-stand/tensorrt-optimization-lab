"""Numerical Linear Algebra sensitivity & outlier-exemption diagnostics for FP8.

Connects Trefethen & Bau matrix perturbation bounds (SVD spectrum, condition number,
effective rank, Frobenius-spectral submultiplicativity) with exact OCP FLOAT8E4M3FN
per-tensor symmetric quantization to explain and automate selective layer exemption
(e.g., exempting 4 outlier ``mlp.Wo`` down-projections out of 132 linear layers).

Key floating-point insight (FP8 E4M3FN vs INT8):
  Unlike uniform INT8, E4M3FN has 4 exponent bits covering normal values [2^-6, 448]
  (a 28,672x normal dynamic range). Moderate crest factors (~10) do NOT break E4M3FN.
  Static per-tensor E4M3FN breaks specifically in gated MLP down-projections (mlp.Wo)
  when rare sink/BOS super-activations (~10^3..10^4 across a 512-sequence calibration
  pool) share one static tensor scale s_X = amax / 448 with normal content tokens
  (~10^-2..10^-1):
    1. Content-token coordinates fall below s_X * 2^-6 into the 3-bit subnormal /
       zero-flush regime (underflow amplification on normal tokens).
    2. Half-ULP rounding (2^-4 = 6.25%) on the super-activation channel itself injects
       a large absolute shock into the residual stream when aligned with W's top
       singular directions.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from trtopt.metrics import compare_arrays, compare_classification_outputs

FP8_E4M3FN_MAX = 448.0
FP8_E4M3FN_MIN_NORMAL = 2.0 ** -6  # 0.015625; normal dynamic range 448 / 2^-6 = 28,672x
FP8_E4M3FN_MACHINE_EPS = 2.0 ** -4  # 3 mantissa bits -> half-ULP relative bound 0.0625


def _build_e4m3fn_positive_grid() -> np.ndarray:
    """Build all 127 positive finite OCP FLOAT8E4M3FN values (bias=7, no Inf, 0x7F=NaN)."""
    values: List[float] = []
    for exp_bits in range(0, 16):
        for mant_bits in range(0, 8):
            if exp_bits == 0 and mant_bits == 0:
                continue
            if exp_bits == 15 and mant_bits == 7:
                continue
            if exp_bits == 0:
                val = (mant_bits / 8.0) * (2.0 ** (1 - 7))
            else:
                val = (1.0 + mant_bits / 8.0) * (2.0 ** (exp_bits - 7))
            values.append(val)
    return np.array(sorted(values), dtype=np.float64)


_E4M3_POS_GRID = _build_e4m3fn_positive_grid()
_E4M3_FULL_GRID = np.concatenate((-_E4M3_POS_GRID[::-1], np.array([0.0]), _E4M3_POS_GRID))
_E4M3_MIDPOINTS = 0.5 * (_E4M3_FULL_GRID[:-1] + _E4M3_FULL_GRID[1:])


def quantize_dequantize_fp8_e4m3(
    tensor: np.ndarray, amax: Optional[float] = None
) -> Tuple[np.ndarray, float]:
    """Exact per-tensor symmetric OCP FLOAT8E4M3FN quantize-dequantize simulation."""
    arr = np.asarray(tensor, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("FP8 E4M3FN quantization requires finite input tensor")
    observed_amax = float(np.max(np.abs(arr))) if amax is None else float(amax)
    if observed_amax <= 0.0:
        return np.zeros_like(arr), 1.0

    scale = observed_amax / FP8_E4M3FN_MAX
    scaled = np.clip(arr / scale, -FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)
    idx = np.searchsorted(_E4M3_MIDPOINTS, scaled, side="right")
    flat_scaled = scaled.ravel()
    flat_idx = idx.ravel()
    candidates = np.where((flat_idx > 0) & (flat_idx <= len(_E4M3_MIDPOINTS)))[0]
    if candidates.size > 0:
        m_idx = flat_idx[candidates] - 1
        ties = np.abs(flat_scaled[candidates] - _E4M3_MIDPOINTS[m_idx]) <= 1e-15
        odd = (flat_idx[candidates] % 2) == 1
        adjust = candidates[ties & odd]
        if adjust.size > 0:
            flat_idx[adjust] -= 1
            idx = flat_idx.reshape(scaled.shape)
    dequant = _E4M3_FULL_GRID[idx] * scale
    return dequant, scale


def analyze_linear_layer_fp8(
    name: str,
    weight: np.ndarray,
    activations: np.ndarray,
) -> Dict[str, Any]:
    """Compute SVD / condition-number / E4M3FN subnormal-underflow diagnostics for Y = X W^T."""
    w = np.asarray(weight, dtype=np.float64)
    x = np.asarray(activations, dtype=np.float64)
    if w.ndim != 2 or x.ndim != 2:
        raise ValueError("weight [d_out, d_in] and activations [N, d_in] must be 2D")
    if w.shape[1] != x.shape[1]:
        raise ValueError("in_features mismatch: %s vs %s" % (w.shape, x.shape))

    singular_values = np.linalg.svd(w, compute_uv=False)
    sigma_max = float(singular_values[0])
    sigma_min = float(singular_values[-1])
    cond_2 = sigma_max / max(sigma_min, 1e-12)
    frob_w_sq = float(np.sum(np.square(singular_values)))
    effective_rank = frob_w_sq / max(sigma_max * sigma_max, 1e-24)

    x_amax = float(np.max(np.abs(x)))
    x_rms = float(np.sqrt(np.mean(np.square(x))))
    crest_factor_x = x_amax / max(x_rms, 1e-12)

    w_q, w_scale = quantize_dequantize_fp8_e4m3(w)
    x_q, x_scale = quantize_dequantize_fp8_e4m3(x)
    dw = w_q - w
    dx = x_q - x

    # Fraction of non-zero activation entries forced below E4M3FN normal range (< s_X * 2^-6)
    nonzero_mask = np.abs(x) > 1e-12
    if np.any(nonzero_mask):
        subnormal_mask = (np.abs(x) / max(x_scale, 1e-30)) < FP8_E4M3FN_MIN_NORMAL
        subnormal_underflow_frac = float(
            np.count_nonzero(nonzero_mask & subnormal_mask) / np.count_nonzero(nonzero_mask)
        )
    else:
        subnormal_underflow_frac = 0.0

    y_ref = x @ w.T
    y_fp8 = x_q @ w_q.T
    dy = y_fp8 - y_ref

    norm_x = max(float(np.linalg.norm(x, ord="fro")), 1e-12)
    norm_y = max(float(np.linalg.norm(y_ref, ord="fro")), 1e-12)
    norm_dx = float(np.linalg.norm(dx, ord="fro"))
    norm_dw_2 = float(np.linalg.norm(dw, ord=2))
    norm_dy = float(np.linalg.norm(dy, ord="fro"))

    # Frobenius-spectral submultiplicative upper bound:
    # ||dY||_F <= ||dX||_F ||W||_2 + ||X||_F ||dW||_2 + ||dX||_F ||dW||_2
    abs_upper_bound = norm_dx * sigma_max + norm_x * norm_dw_2 + norm_dx * norm_dw_2
    rel_upper_bound = abs_upper_bound / norm_y
    rel_empirical = norm_dy / norm_y

    # Per-row (per-token) relative L2 error: reveals content-token degradation even when
    # one rare BOS/sink super-activation dominates the global Frobenius norm ||Y||_F!
    row_norm_y = np.maximum(np.linalg.norm(y_ref, axis=1), 1e-12)
    row_norm_dy = np.linalg.norm(dy, axis=1)
    per_token_rel = row_norm_dy / row_norm_y
    token_rel_p95 = float(np.percentile(per_token_rel, 95.0))
    token_rel_mean = float(np.mean(per_token_rel))
    residual_max_abs = float(np.max(np.abs(dy)))

    # Composite sensitivity score combining per-token relative distortion and residual shock
    sensitivity_score = token_rel_p95 * (1.0 + np.log1p(residual_max_abs))

    return {
        "name": name,
        "shape": [int(w.shape[0]), int(w.shape[1])],
        "sigma_max": sigma_max,
        "sigma_min": sigma_min,
        "condition_number_2": cond_2,
        "effective_rank": effective_rank,
        "activation_amax": x_amax,
        "activation_rms": x_rms,
        "activation_crest_factor": crest_factor_x,
        "e4m3_subnormal_underflow_fraction": subnormal_underflow_frac,
        "x_rel_perturbation": norm_dx / norm_x,
        "w_spectral_rel_perturbation": norm_dw_2 / max(sigma_max, 1e-12),
        "output_rel_fro_error": rel_empirical,
        "per_token_rel_error_mean": token_rel_mean,
        "per_token_rel_error_p95": token_rel_p95,
        "residual_max_abs_error": residual_max_abs,
        "sensitivity_score": float(sensitivity_score),
        "trefethen_rel_upper_bound": rel_upper_bound,
        "bound_holds": bool(rel_empirical <= rel_upper_bound + 1e-12),
        "x_fp8_scale": x_scale,
        "w_fp8_scale": w_scale,
    }


def select_fp8_exempt_layers(
    layer_reports: Sequence[Dict[str, Any]],
    skip_k: int = 4,
    metric: str = "sensitivity_score",
) -> List[str]:
    """Select top-k sensitivity outliers to keep in FP16/BF16 during selective FP8 Q/DQ."""
    if skip_k <= 0:
        return []
    ranked = sorted(layer_reports, key=lambda item: float(item[metric]), reverse=True)
    return [str(item["name"]) for item in ranked[:skip_k]]


def run_synthetic_encoder_skip4_study(
    num_blocks: int = 22,
    hidden_dim: int = 64,
    num_labels: int = 27,
    num_samples: int = 48,
    outlier_blocks: Sequence[int] = (3, 9, 15, 20),
    skip_k: int = 4,
    seed: int = 202612,
) -> Dict[str, Any]:
    """Reproduce the 22-block (132-MatMul) selective FP8 ``skip4`` mechanism end-to-end.

    Models 48 content samples plus 1 rare sink/BOS calibration sample: in 4 designated
    blocks, gated MLP activations exhibit a realistic super-activation spike (~4500) on the
    sink row while content samples sit around ~0.12. Static per-tensor E4M3FN scale
    (amax / 448 ~ 10.0) pushes content-sample coordinates below 10.0 * 2^-6 = 0.156 into
    subnormal/zero underflow across all 48 content rows unless those 4 ``mlp.Wo`` layers
    are exempted to FP16.
    """
    rng = np.random.default_rng(seed)
    sub_ops = ("attn.Wq", "attn.Wk", "attn.Wv", "attn.Wo", "mlp.Wi", "mlp.Wo")
    outlier_set = set(outlier_blocks)

    # Row 0 is a sink/BOS calibration token; rows 1..num_samples are normal content vectors
    total_rows = num_samples + 1
    h = rng.normal(0.0, 0.25, size=(total_rows, hidden_dim))
    blocks_params: List[Dict[str, np.ndarray]] = []
    layer_reports: List[Dict[str, Any]] = []

    def _rmsnorm(z: np.ndarray) -> np.ndarray:
        return z / np.sqrt(np.mean(np.square(z), axis=-1, keepdims=True) + 1e-6)

    h_cal = h.copy()
    for b_idx in range(num_blocks):
        params: Dict[str, np.ndarray] = {}
        for op in sub_ops:
            w = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim))
            if op == "mlp.Wo" and b_idx in outlier_set:
                u, s, vt = np.linalg.svd(w, full_matrices=False)
                s[0] *= 3.5
                w = (u * s) @ vt
            params[op] = w

        h_norm = _rmsnorm(h_cal)
        q = h_norm @ params["attn.Wq"].T
        k = h_norm @ params["attn.Wk"].T
        v = h_norm @ params["attn.Wv"].T
        for op in ("attn.Wq", "attn.Wk", "attn.Wv"):
            layer_reports.append(
                analyze_linear_layer_fp8(f"layer.{b_idx}.{op}", params[op], h_norm)
            )

        attn_ctx = 0.5 * (q + v) + 0.1 * k + 0.15 * np.mean(v, axis=0, keepdims=True)
        layer_reports.append(
            analyze_linear_layer_fp8(f"layer.{b_idx}.attn.Wo", params["attn.Wo"], attn_ctx)
        )
        h_mid = h_cal + 0.25 * (attn_ctx @ params["attn.Wo"].T)

        h_mlp_in = _rmsnorm(h_mid)
        layer_reports.append(
            analyze_linear_layer_fp8(f"layer.{b_idx}.mlp.Wi", params["mlp.Wi"], h_mlp_in)
        )
        # Multiplicative GeGLU-style gated activation before mlp.Wo (no RMSNorm before Wo!)
        mlp_act = 0.35 * np.tanh(h_mlp_in @ params["mlp.Wi"].T)
        if b_idx in outlier_set:
            # Rare BOS/sink row (row 0) carries a massive post-gating super-activation (~28000),
            # setting static tensor scale s_X = amax/448 ~ 62.5 across the calibration pool and
            # pushing O(0.35) content activations into E4M3 subnormal/zero underflow (< 62.5 * 2^-6 = 0.98).
            mlp_act[0, 0] = 95000.0 + 1000.0 * b_idx

        layer_reports.append(
            analyze_linear_layer_fp8(f"layer.{b_idx}.mlp.Wo", params["mlp.Wo"], mlp_act)
        )
        h_cal = h_mid + 0.80 * (mlp_act @ params["mlp.Wo"].T)
        blocks_params.append(params)

    head_w = rng.normal(0.0, 1.4 / np.sqrt(hidden_dim), size=(num_labels, hidden_dim))
    content_logits_ref = _rmsnorm(h_cal[1:]) @ head_w.T
    head_b = -np.median(content_logits_ref, axis=0) - 0.15

    def _forward_content_probs(exempt_names: Set[str]) -> np.ndarray:
        cur = h.copy()
        for b_idx, params in enumerate(blocks_params):
            def _lin(op_name: str, x_in: np.ndarray, w_mat: np.ndarray) -> np.ndarray:
                full = f"layer.{b_idx}.{op_name}"
                if full in exempt_names:
                    return x_in @ w_mat.T
                xq, _ = quantize_dequantize_fp8_e4m3(x_in)
                wq, _ = quantize_dequantize_fp8_e4m3(w_mat)
                return xq @ wq.T

            cur_norm = _rmsnorm(cur)
            q = _lin("attn.Wq", cur_norm, params["attn.Wq"])
            k = _lin("attn.Wk", cur_norm, params["attn.Wk"])
            v = _lin("attn.Wv", cur_norm, params["attn.Wv"])
            attn_ctx = 0.5 * (q + v) + 0.1 * k + 0.15 * np.mean(v, axis=0, keepdims=True)
            cur_mid = cur + 0.25 * _lin("attn.Wo", attn_ctx, params["attn.Wo"])
            cur_mlp_in = _rmsnorm(cur_mid)
            mlp_act = 0.35 * np.tanh(_lin("mlp.Wi", cur_mlp_in, params["mlp.Wi"]))
            if b_idx in outlier_set:
                mlp_act[0, 0] = 95000.0 + 1000.0 * b_idx
            cur = cur_mid + 0.80 * _lin("mlp.Wo", mlp_act, params["mlp.Wo"])
        logits = _rmsnorm(cur[1:]) @ head_w.T + head_b
        return 1.0 / (1.0 + np.exp(-logits))

    all_names = {str(r["name"]) for r in layer_reports}
    probs_fp32 = _forward_content_probs(all_names)
    probs_naive_fp8 = _forward_content_probs(set())

    exempt_top_k = select_fp8_exempt_layers(layer_reports, skip_k=skip_k)
    probs_skip_k = _forward_content_probs(set(exempt_top_k))

    naive_parity = compare_classification_outputs(probs_fp32, probs_naive_fp8, thresholds=(0.4, 0.5))
    skip_parity = compare_classification_outputs(probs_fp32, probs_skip_k, thresholds=(0.4, 0.5))
    naive_err = compare_arrays(probs_fp32, probs_naive_fp8)
    skip_err = compare_arrays(probs_fp32, probs_skip_k)

    ranked = sorted(layer_reports, key=lambda r: float(r["sensitivity_score"]), reverse=True)
    return {
        "total_linear_layers": len(layer_reports),
        "fp8_quantized_layers": len(layer_reports) - len(exempt_top_k),
        "fp8_coverage_ratio": round(
            (len(layer_reports) - len(exempt_top_k)) / float(len(layer_reports)), 4
        ),
        "selected_exempt_layers": exempt_top_k,
        "top6_sensitive_layers": [
            {
                "name": r["name"],
                "crest_factor": round(float(r["activation_crest_factor"]), 2),
                "cond_2": round(float(r["condition_number_2"]), 2),
                "subnormal_underflow_frac": round(
                    float(r["e4m3_subnormal_underflow_fraction"]), 4
                ),
                "per_token_rel_error_p95": round(float(r["per_token_rel_error_p95"]), 5),
                "sensitivity_score": round(float(r["sensitivity_score"]), 5),
            }
            for r in ranked[:6]
        ],
        "all_perturbation_bounds_hold": all(bool(r["bound_holds"]) for r in layer_reports),
        "naive_full_fp8": {
            "max_abs_prob_error": round(float(naive_err["max_abs_error"]), 5),
            "rmse_prob_error": round(float(naive_err["rmse"]), 5),
            "flips_at_0.40": naive_parity["thresholds"]["0.4000"]["total_label_flips"],
            "flips_at_0.50": naive_parity["thresholds"]["0.5000"]["total_label_flips"],
        },
        "selective_fp8_skip4": {
            "max_abs_prob_error": round(float(skip_err["max_abs_error"]), 5),
            "rmse_prob_error": round(float(skip_err["rmse"]), 5),
            "flips_at_0.40": skip_parity["thresholds"]["0.4000"]["total_label_flips"],
            "flips_at_0.50": skip_parity["thresholds"]["0.5000"]["total_label_flips"],
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SVD / E4M3FN subnormal-underflow selective FP8 sensitivity study (skip4)"
    )
    parser.add_argument("--skip-k", type=int, default=4)
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args(argv)
    summary = run_synthetic_encoder_skip4_study(skip_k=args.skip_k)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
