from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence

import numpy as np


def compare_arrays(
    reference: np.ndarray,
    candidate: np.ndarray,
    tolerance: float = 1e-12,
    relative_floor: float = 0.05,
) -> Dict[str, Any]:
    """Return stable numerical diagnostics for two model output tensors.

    Explicitly tracks non-finite values (NaN/Inf) so downstream promotion gates
    cannot be bypassed by IEEE-754 ``NaN > threshold == False`` semantics.
    """
    if reference.shape != candidate.shape:
        raise ValueError("shape mismatch: %s versus %s" % (reference.shape, candidate.shape))
    reference_input = np.asarray(reference)
    candidate_input = np.asarray(candidate)
    reference_f64 = np.asarray(reference_input, dtype=np.float64)
    candidate_f64 = np.asarray(candidate_input, dtype=np.float64)

    ref_finite = np.isfinite(reference_f64)
    cand_finite = np.isfinite(candidate_f64)
    both_finite = ref_finite & cand_finite
    non_finite_ref = int(reference_f64.size - np.count_nonzero(ref_finite))
    non_finite_cand = int(candidate_f64.size - np.count_nonzero(cand_finite))
    all_finite = (non_finite_ref == 0) and (non_finite_cand == 0)

    if np.any(both_finite):
        ref_valid = reference_f64[both_finite]
        cand_valid = candidate_f64[both_finite]
        difference = cand_valid - ref_valid
        absolute = np.abs(difference)
        relative = absolute / np.maximum(np.abs(ref_valid), tolerance)
        relative_mask = np.abs(ref_valid) >= relative_floor
        denom = float(np.linalg.norm(ref_valid) * np.linalg.norm(cand_valid))
        cosine = None if denom == 0.0 else float(np.dot(ref_valid, cand_valid) / denom)
        max_abs = float(np.max(absolute))
        mean_abs = float(np.mean(absolute))
        rmse = float(np.sqrt(np.mean(np.square(difference))))
        max_rel = float(np.max(relative[relative_mask])) if np.any(relative_mask) else 0.0
        near_zero_abs = float(np.max(absolute[~relative_mask])) if np.any(~relative_mask) else 0.0
        changed = int(np.count_nonzero(absolute > tolerance)) + int(reference_f64.size - np.count_nonzero(both_finite))
    else:
        max_abs = 0.0 if reference_f64.size == 0 else float("inf")
        mean_abs = 0.0 if reference_f64.size == 0 else float("inf")
        rmse = 0.0 if reference_f64.size == 0 else float("inf")
        max_rel = 0.0 if reference_f64.size == 0 else float("inf")
        near_zero_abs = 0.0 if reference_f64.size == 0 else float("inf")
        cosine = None
        changed = int(reference_f64.size)

    return {
        "shape": list(reference_f64.shape),
        "dtype_reference": str(reference_input.dtype),
        "dtype_candidate": str(candidate_input.dtype),
        "all_finite": all_finite,
        "non_finite_reference": non_finite_ref,
        "non_finite_candidate": non_finite_cand,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "rmse": rmse,
        "relative_floor": relative_floor,
        "max_rel_error": max_rel,
        "near_zero_max_abs_error": near_zero_abs,
        "cosine_similarity": cosine,
        "changed_elements": changed,
        "elements": int(reference_f64.size),
    }


def compare_classification_outputs(
    reference_probs: np.ndarray,
    candidate_probs: np.ndarray,
    thresholds: Sequence[float] = (0.4, 0.5),
    decimals: Iterable[int] = (1, 2, 3, 4),
) -> Dict[str, Any]:
    """Application-level parity diagnostics for multi-label / classification probabilities.

    Measures:
    1. Decision-boundary label flips (FP/FN relative to FP32 reference) across operating thresholds.
    2. Fixed-decimal rounding jump rates (1/2/3/4 decimal places) used in cross-backend parity audits.
    3. Row-wise top-1 agreement when outputs are at least 2D with >=2 classes.
    """
    ref = np.asarray(reference_probs, dtype=np.float64)
    cand = np.asarray(candidate_probs, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError("shape mismatch: %s versus %s" % (ref.shape, cand.shape))
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(cand))):
        raise ValueError("classification parity requires finite probability tensors")

    threshold_reports: Dict[str, Any] = {}
    for thr in thresholds:
        ref_pos = ref >= thr
        cand_pos = cand >= thr
        fp = int(np.count_nonzero(cand_pos & (~ref_pos)))
        fn = int(np.count_nonzero((~cand_pos) & ref_pos))
        flips = fp + fn
        total = int(ref.size)
        if ref.ndim >= 2:
            flat_rows = ref.reshape(-1, ref.shape[-1])
            cand_rows = cand.reshape(-1, cand.shape[-1])
            per_label_flips = np.mean((flat_rows >= thr) != (cand_rows >= thr), axis=0)
            max_label_flip_rate = float(np.max(per_label_flips)) if per_label_flips.size else 0.0
        else:
            max_label_flip_rate = float(flips / total) if total else 0.0
        key = "%.4f" % thr
        threshold_reports[key] = {
            "threshold": float(thr),
            "false_positives_vs_ref": fp,
            "false_negatives_vs_ref": fn,
            "total_label_flips": flips,
            "flip_rate": float(flips / total) if total else 0.0,
            "max_per_label_flip_rate": max_label_flip_rate,
            "zero_flip": flips == 0,
        }

    decimal_jumps: Dict[str, float] = {}
    decimal_mismatches: Dict[str, float] = {}
    for d in decimals:
        key = "%ddp" % d
        if ref.size == 0:
            decimal_jumps[key] = 0.0
            decimal_mismatches[key] = 0.0
        else:
            ref_r = np.round(ref, d)
            cand_r = np.round(cand, d)
            jumped = ref_r != cand_r
            # True multi-step mismatch (> 1 unit in the d-th decimal place, excluding half-way rounding jitter)
            mismatched = np.abs(ref_r - cand_r) > (1.5 * (10.0 ** (-d)))
            decimal_jumps[key] = float(np.count_nonzero(jumped) / ref.size)
            decimal_mismatches[key] = float(np.count_nonzero(mismatched) / ref.size)

    top1_agreement = None
    if ref.ndim >= 2 and ref.shape[-1] >= 2 and ref.size > 0:
        ref_rows = ref.reshape(-1, ref.shape[-1])
        cand_rows = cand.reshape(-1, cand.shape[-1])
        top1_agreement = float(np.mean(np.argmax(ref_rows, axis=-1) == np.argmax(cand_rows, axis=-1)))

    return {
        "thresholds": threshold_reports,
        "decimal_jump_rates": decimal_jumps,
        "decimal_mismatch_rates": decimal_mismatches,
        "top1_agreement": top1_agreement,
    }
