from __future__ import annotations

import argparse
import os
from typing import Optional, List

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_fixtures(output_dir: str, samples: int = 26, labels: int = 27, seed: int = 20261215) -> None:
    """Create deterministic multi-label probability fixtures for quality-gate validation.

    Models three realistic TensorRT quantization / kernel export regimes:
    1. ``fp32_gold.npy``: IEEE FP32 reference probabilities across 26 samples x 27 heads.
    2. ``fp8_skip4_candidate.npy``: selective FP8 (outlier projection layers kept in FP16),
       preserving strict zero decision-boundary flips at thresholds 0.40 and 0.50.
    3. ``fp8_naive_all_candidate.npy``: naive full-graph FP8 without outlier exemption,
       inducing logit drift near decision boundaries that flips labels.
    """
    rng = np.random.default_rng(seed)
    logits = rng.normal(loc=-1.8, scale=2.2, size=(samples, labels)).astype(np.float32)
    # Keep gold samples at realistic margins away from 0.40 / 0.50 so selective FP8 is zero-flip,
    # while naive outlier quantization still crosses the boundary on two outlier rows.
    probs_ref = _sigmoid(logits)
    for thr in (0.40, 0.50):
        close = np.abs(probs_ref - thr) < 0.025
        logits = np.where(close, logits + 0.25, logits)
    probs_ref = _sigmoid(logits).astype(np.float32)

    # Selective FP8 (exempting outlier projections): small bounded perturbation
    selective_delta = rng.normal(loc=0.0, scale=0.004, size=logits.shape).astype(np.float32)
    probs_selective = np.clip(_sigmoid(logits + selective_delta), 0.0, 1.0).astype(np.float32)

    # Naive FP8 (outlier MLP down-projection clipped/saturated): flips near-boundary samples
    naive_logits = logits.copy()
    naive_logits[0, 3] = 0.35 if probs_ref[0, 3] < 0.40 else -0.85
    naive_logits[1, 7] = 0.45 if probs_ref[1, 7] < 0.50 else -0.75
    probs_naive = _sigmoid(naive_logits + selective_delta * 2.5).astype(np.float32)

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "fp32_gold.npy"), probs_ref)
    np.save(os.path.join(output_dir, "fp8_skip4_candidate.npy"), probs_selective)
    np.save(os.path.join(output_dir, "fp8_naive_all_candidate.npy"), probs_naive)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate multi-label probability gate fixtures")
    parser.add_argument("--output-dir", default="results/multilabel-gate")
    parser.add_argument("--samples", type=int, default=26)
    parser.add_argument("--labels", type=int, default=27)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args(argv)
    generate_fixtures(args.output_dir, samples=args.samples, labels=args.labels, seed=args.seed)
    print("Generated multi-label gate fixtures in " + args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
