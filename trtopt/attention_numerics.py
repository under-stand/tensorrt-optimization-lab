"""Numerical Linear Algebra of Attention: Online Softmax Tiling & Low-Rank KV (GQA/MLA).

Bridges W3-W4 Numerical Linear Algebra theory with TensorRT / LLM serving practice:
  1. FlashAttention tiled online-softmax rescaling (Milakov & Gimelshein / Dao et al.):
     proves exact equivalence up to floating-point associativity without O(T^2) HBM
     materialization.
  2. All-PAD row hazard in PyTorch SDPA -> ONNX -> TensorRT 10:
     proves why `-inf` masking produces `0/0 = NaN` (forcing `IsNaN + Where` post-guards
     that break Myelin `_gemm_mha_v2` fusion), whereas `-10000.0` additive masking keeps
     every tile state finite while achieving `exp(-10000) == 0.0` bit-exact zero leakage
     on valid query tokens.
  3. Column-space coarse-graining (MHA vs GQA vs DeepSeek MLA low-rank KV latent
     `C_KV = X W_DKV` + weight absorption `(Q W_UK^T) C_KV^T` and Eckart-Young SVD bound).
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Optional, Tuple

import numpy as np


def materialized_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    additive_mask: Optional[np.ndarray] = None,
    isnan_zero_guard: bool = False,
) -> np.ndarray:
    """Standard O(T^2) materialized scaled dot-product attention (reference).

    Shapes: q [T_q, d], k [T_k, d], v [T_k, d_v], additive_mask [T_q, T_k].
    """
    qf = np.asarray(q, dtype=np.float64)
    kf = np.asarray(k, dtype=np.float64)
    vf = np.asarray(v, dtype=np.float64)
    scale = 1.0 / np.sqrt(float(qf.shape[-1]))
    scores = (qf @ kf.T) * scale
    if additive_mask is not None:
        scores = scores + np.asarray(additive_mask, dtype=np.float64)

    row_max = np.max(scores, axis=-1, keepdims=True)
    # Note: when an entire row is -inf, scores - (-inf) produces (-inf) - (-inf) = NaN!
    with np.errstate(invalid="ignore"):
        exp_scores = np.exp(scores - row_max)
        denom = np.sum(exp_scores, axis=-1, keepdims=True)
        probs = exp_scores / denom
    if isnan_zero_guard:
        probs = np.where(np.isnan(probs), 0.0, probs)
    return probs @ vf


def flash_tiled_online_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    block_n: int = 32,
    additive_mask: Optional[np.ndarray] = None,
    compute_dtype: Any = np.float64,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """IO-aware single-pass tiled online softmax attention without O(T^2) score storage.

    Maintains running per-row statistics `(m_i, l_i, o_i)` across key/value tiles:
      m_new = max(m_old, tile_max)
      alpha = exp(m_old - m_new)
      P_tilde = exp(S_tile - m_new)
      l_new = alpha * l_old + rowsum(P_tilde)
      o_new = alpha * o_old + P_tilde @ V_tile
    Final output: `o_i / l_i`.
    """
    if block_n <= 0:
        raise ValueError("block_n must be positive")
    dt = np.dtype(compute_dtype)
    qf = np.asarray(q, dtype=dt)
    kf = np.asarray(k, dtype=dt)
    vf = np.asarray(v, dtype=dt)
    t_q, d = qf.shape
    t_k, d_v = vf.shape
    scale = dt.type(1.0 / np.sqrt(float(d)))

    m = np.full((t_q, 1), -np.inf, dtype=np.float64)
    l_sum = np.zeros((t_q, 1), dtype=np.float64)
    acc = np.zeros((t_q, d_v), dtype=np.float64)
    peak_score_tile_elems = 0

    for start in range(0, t_k, block_n):
        end = min(start + block_n, t_k)
        k_tile = kf[start:end]
        v_tile = vf[start:end]
        s_tile = (qf.astype(np.float64) @ k_tile.astype(np.float64).T) * float(scale)
        if additive_mask is not None:
            s_tile = s_tile + np.asarray(additive_mask[:, start:end], dtype=np.float64)
        peak_score_tile_elems = max(peak_score_tile_elems, int(s_tile.size))

        tile_max = np.max(s_tile, axis=-1, keepdims=True)
        m_new = np.maximum(m, tile_max)
        with np.errstate(invalid="ignore"):
            alpha = np.exp(m - m_new)
            p_tilde = np.exp(s_tile - m_new)
        l_sum = alpha * l_sum + np.sum(p_tilde, axis=-1, keepdims=True)
        acc = alpha * acc + (p_tilde @ v_tile.astype(np.float64))
        m = m_new

    with np.errstate(invalid="ignore", divide="ignore"):
        out = acc / l_sum

    stats = {
        "t_q": int(t_q),
        "t_k": int(t_k),
        "block_n": int(block_n),
        "materialized_score_elements": int(t_q * t_k),
        "peak_tiled_score_elements": peak_score_tile_elems,
        "sram_tile_memory_ratio": round(
            float(peak_score_tile_elems) / float(max(1, t_q * t_k)), 6
        ),
        "all_finite": bool(np.all(np.isfinite(out))),
        "non_finite_elements": int(out.size - np.count_nonzero(np.isfinite(out))),
    }
    return out, stats


def audit_all_pad_mask_hazard(
    seq_len: int = 128,
    valid_len: int = 37,
    head_dim: int = 64,
    additive_pad_value: float = -10000.0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compare `-inf` (requires IsNaN+Where, blocks TRT FMHA) vs `-10000.0` additive mask."""
    if not (0 < valid_len < seq_len):
        raise ValueError("require 0 < valid_len < seq_len to test valid + PAD rows")
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 0.5, size=(seq_len, head_dim))
    k = rng.normal(0.0, 0.5, size=(seq_len, head_dim))
    v = rng.normal(0.0, 0.5, size=(seq_len, head_dim))

    # Bidirectional encoder mask with padded positions [valid_len : seq_len]
    valid_cols = np.arange(seq_len)[None, :] < valid_len
    valid_rows = np.arange(seq_len)[:, None] < valid_len
    active_2d = valid_rows & valid_cols

    mask_neg_inf = np.where(active_2d, 0.0, -np.inf)
    # Standard additive key-padding mask used in TRT FMHA-friendly export:
    # masks padded keys (-10000.0) across all rows without -inf / IsNaN!
    mask_additive_key_only = np.where(valid_cols, 0.0, additive_pad_value)
    mask_additive_key_broadcast = np.broadcast_to(mask_additive_key_only, (seq_len, seq_len))

    # 1. Raw -inf without IsNaN guard -> PAD rows blow up to NaN!
    raw_neg_inf, stats_neg_inf = flash_tiled_online_attention(
        q, k, v, block_n=32, additive_mask=mask_neg_inf
    )
    # 2. PyTorch SDPA reference with IsNaN -> 0 guard
    ref_sdpa_guarded = materialized_attention(
        q, k, v, additive_mask=mask_neg_inf, isnan_zero_guard=True
    )
    # 3. Clean -10000.0 additive key mask via tiled FMHA (no IsNaN node needed!)
    clean_fmha, stats_clean = flash_tiled_online_attention(
        q, k, v, block_n=32, additive_mask=mask_additive_key_broadcast
    )

    valid_diff = np.abs(clean_fmha[:valid_len] - ref_sdpa_guarded[:valid_len])
    return {
        "seq_len": seq_len,
        "valid_len": valid_len,
        "neg_inf_unprotected_non_finite": stats_neg_inf["non_finite_elements"],
        "clean_additive_all_finite": stats_clean["all_finite"],
        "valid_rows_max_abs_vs_sdpa": float(np.max(valid_diff)),
        "valid_rows_rmse_vs_sdpa": float(np.sqrt(np.mean(np.square(valid_diff)))),
        "exp_neg_10000_underflows_to_exact_zero": float(np.exp(additive_pad_value)) == 0.0,
    }


def analyze_mla_low_rank_kv_and_absorption(
    seq_len: int = 96,
    d_model: int = 128,
    num_heads: int = 8,
    num_gqa_groups: int = 2,
    mla_latent_rank: int = 32,
    dtype_bytes: int = 2,
    seed: int = 7,
) -> Dict[str, Any]:
    """Compare MHA, GQA, and MLA low-rank latent KV cache + weight absorption equivalence.

    Verifies two core W3-W4 NLA results:
      1. MLA Weight Absorption Identity:
         Unabsorbed key `k_{t,h} = c_t W_{UK,h}^T` where `c_t = x_t W_{DKV}^T in R^{d_c}`.
         For any query `q_{s,h} in R^{d_h}`, bilinear pairing satisfies:
           `<q_{s,h}, k_{t,h}> = q_{s,h}^T (W_{UK,h} c_t^T) = (q_{s,h}^T W_{UK,h}) c_t^T`
         so decode caches ONLY `c_t` (`d_c` floats/token instead of `2 * H * d_h`) without
         materializing `K` or `V` in HBM!
      2. Eckart-Young Truncated SVD Perturbation:
         Approximating full `K` by rank-`r` projection `K_r` bounds score perturbation by
         `||Q (K - K_r)^T||_2 / sqrt(d_h) <= ||Q||_2 * sigma_{r+1}(K) / sqrt(d_h)`.
    """
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    d_head = d_model // num_heads
    rng = np.random.default_rng(seed)

    x = rng.normal(0.0, 0.4, size=(seq_len, d_model))
    w_q = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(num_heads, d_head, d_model))
    w_dkv = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(mla_latent_rank, d_model))
    w_uk = rng.normal(0.0, 1.0 / np.sqrt(mla_latent_rank), size=(num_heads, d_head, mla_latent_rank))
    w_uv = rng.normal(0.0, 1.0 / np.sqrt(mla_latent_rank), size=(num_heads, d_head, mla_latent_rank))

    # Compressed KV latent cached per token: C_KV [T, d_c]
    c_kv = x @ w_dkv.T
    scale = 1.0 / np.sqrt(float(d_head))

    max_abs_absorption_diff = 0.0
    for h in range(num_heads):
        q_h = x @ w_q[h].T  # [T, d_h]
        # Path A (materialize full K_h, V_h in HBM):
        k_h = c_kv @ w_uk[h].T  # [T, d_h]
        v_h = c_kv @ w_uv[h].T  # [T, d_h]
        scores_mat = (q_h @ k_h.T) * scale
        p_mat = np.exp(scores_mat - np.max(scores_mat, axis=-1, keepdims=True))
        p_mat = p_mat / np.sum(p_mat, axis=-1, keepdims=True)
        out_mat = p_mat @ v_h  # [T, d_h]

        # Path B (MLA absorbed decode/query projection — only reads C_KV from KV cache!):
        q_absorbed = q_h @ w_uk[h]  # [T, d_c]
        scores_abs = (q_absorbed @ c_kv.T) * scale
        p_abs = np.exp(scores_abs - np.max(scores_abs, axis=-1, keepdims=True))
        p_abs = p_abs / np.sum(p_abs, axis=-1, keepdims=True)
        latent_ctx = p_abs @ c_kv  # [T, d_c]
        out_abs = latent_ctx @ w_uv[h].T  # [T, d_h]

        max_abs_absorption_diff = max(
            max_abs_absorption_diff, float(np.max(np.abs(out_mat - out_abs)))
        )

    # Eckart-Young SVD truncation check on a correlated key matrix
    u_raw, _, vt_raw = np.linalg.svd(rng.normal(size=(seq_len, d_head)), full_matrices=False)
    spectrum = np.exp(-0.18 * np.arange(len(vt_raw)))
    k_corr = (u_raw * spectrum) @ vt_raw
    q_probe = rng.normal(0.0, 0.5, size=(seq_len, d_head))
    rank_r = min(16, d_head // 2)
    u_k, s_k, vt_k = np.linalg.svd(k_corr, full_matrices=False)
    k_rank_r = (u_k[:, :rank_r] * s_k[:rank_r]) @ vt_k[:rank_r, :]

    score_err_2 = float(np.linalg.norm((q_probe @ (k_corr - k_rank_r).T) * scale, ord=2))
    theoretical_bound_2 = float(
        np.linalg.norm(q_probe, ord=2) * float(s_k[rank_r]) * scale
    )

    mha_kv_bytes_per_token = 2 * num_heads * d_head * dtype_bytes
    gqa_kv_bytes_per_token = 2 * num_gqa_groups * d_head * dtype_bytes
    mla_kv_bytes_per_token = mla_latent_rank * dtype_bytes

    return {
        "kv_bytes_per_token_per_layer": {
            "mha": mha_kv_bytes_per_token,
            "gqa": gqa_kv_bytes_per_token,
            "mla_latent": mla_kv_bytes_per_token,
            "mla_vs_mha_compression_x": round(
                float(mha_kv_bytes_per_token) / float(mla_kv_bytes_per_token), 2
            ),
            "mla_vs_gqa_compression_x": round(
                float(gqa_kv_bytes_per_token) / float(mla_kv_bytes_per_token), 2
            ),
        },
        "mla_weight_absorption_max_abs_error": max_abs_absorption_diff,
        "eckart_young_rank_r": rank_r,
        "discarded_sigma_r_plus_1": float(s_k[rank_r]),
        "empirical_score_spectral_error": score_err_2,
        "theoretical_eckart_young_bound": theoretical_bound_2,
        "eckart_young_bound_holds": bool(score_err_2 <= theoretical_bound_2 + 1e-12),
    }


def run_attention_numerics_suite() -> Dict[str, Any]:
    rng = np.random.default_rng(1234)
    q = rng.normal(0.0, 0.6, size=(128, 64))
    k = rng.normal(0.0, 0.6, size=(256, 64))
    v = rng.normal(0.0, 0.6, size=(256, 64))

    ref = materialized_attention(q, k, v)
    tiled_16, stats_16 = flash_tiled_online_attention(q, k, v, block_n=16)
    tiled_64, stats_64 = flash_tiled_online_attention(q, k, v, block_n=64)

    return {
        "online_softmax_tiling": {
            "block16_max_abs_vs_materialized": float(np.max(np.abs(tiled_16 - ref))),
            "block64_max_abs_vs_materialized": float(np.max(np.abs(tiled_64 - ref))),
            "block16_sram_score_ratio": stats_16["sram_tile_memory_ratio"],
        },
        "all_pad_trt_fmha_mask_audit": audit_all_pad_mask_hazard(),
        "mla_low_rank_and_absorption": analyze_mla_low_rank_kv_and_absorption(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run FlashAttention online-softmax tiling, PAD-mask hazard, and MLA low-rank audit"
    )
    parser.add_argument("--output", help="Optional JSON path to save report")
    args = parser.parse_args(argv)
    report = run_attention_numerics_suite()
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
