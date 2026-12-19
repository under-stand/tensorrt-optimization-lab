from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .metrics import compare_arrays, compare_classification_outputs


def _parse_thresholds(raw: str) -> List[float]:
    if not raw.strip():
        return []
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare reference and candidate model outputs")
    parser.add_argument("--reference", required=True, help="reference .npy tensor")
    parser.add_argument("--candidate", required=True, help="candidate .npy tensor")
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--relative-floor", type=float, default=0.05)
    parser.add_argument(
        "--thresholds",
        default="",
        help="optional comma-separated probability thresholds (e.g. 0.4,0.5) for label-flip parity",
    )
    parser.add_argument("--metadata", help="optional JSON metadata to copy into the report")
    args = parser.parse_args(argv)
    reference = np.load(args.reference)
    candidate = np.load(args.candidate)
    metrics = compare_arrays(reference, candidate, args.tolerance, args.relative_floor)
    report: Dict[str, Any] = {"metrics": metrics}
    thresholds = _parse_thresholds(args.thresholds)
    if thresholds and metrics["all_finite"]:
        report["application_metrics"] = compare_classification_outputs(
            reference, candidate, thresholds=thresholds
        )
    if args.metadata:
        with open(args.metadata, "r", encoding="utf-8") as handle:
            report["metadata"] = json.load(handle)
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=True, indent=2)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
