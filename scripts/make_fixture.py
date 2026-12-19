#!/usr/bin/env python3
import argparse
import os

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Create deterministic output tensors for local testing")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--noise", type=float, default=0.0005)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.RandomState(17)
    reference = rng.normal(0.0, 1.0, size=(2, 8, 16)).astype(np.float32)
    candidate = reference + rng.normal(0.0, args.noise, size=reference.shape).astype(np.float32)
    np.save(os.path.join(args.output_dir, "reference.npy"), reference)
    np.save(os.path.join(args.output_dir, "candidate.npy"), candidate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
