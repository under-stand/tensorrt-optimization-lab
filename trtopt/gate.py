from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Optional


def evaluate_gate(
    payload: Dict[str, Any],
    max_abs: float,
    max_rel: float,
    min_cosine: Optional[float] = None,
    require_finite: bool = True,
    max_label_flips: Optional[int] = None,
    max_1dp_jump_rate: Optional[float] = None,
) -> List[str]:
    metrics = payload["metrics"]
    failures: List[str] = []

    all_finite = metrics.get("all_finite", True)
    if require_finite and not all_finite:
        failures.append(
            "non-finite elements detected (ref=%d, cand=%d)"
            % (metrics.get("non_finite_reference", 0), metrics.get("non_finite_candidate", 0))
        )

    max_abs_val = float(metrics["max_abs_error"])
    max_rel_val = float(metrics["max_rel_error"])
    if not math.isfinite(max_abs_val) or max_abs_val > max_abs:
        failures.append("max_abs_error %.8g > %.8g" % (max_abs_val, max_abs))
    if not math.isfinite(max_rel_val) or max_rel_val > max_rel:
        failures.append("max_rel_error %.8g > %.8g" % (max_rel_val, max_rel))
    if min_cosine is not None:
        cos_val = metrics.get("cosine_similarity")
        if cos_val is None or not math.isfinite(float(cos_val)) or float(cos_val) < min_cosine:
            failures.append("cosine_similarity %.8g < %.8g" % (cos_val or 0.0, min_cosine))

    app = payload.get("application_metrics") or {}
    if max_label_flips is not None:
        thresholds = app.get("thresholds")
        if not thresholds:
            failures.append("application_metrics.thresholds missing for --max-label-flips check")
        else:
            for key, info in sorted(thresholds.items()):
                flips = int(info["total_label_flips"])
                if flips > max_label_flips:
                    failures.append(
                        "threshold %s label_flips %d > %d (fp=%d, fn=%d)"
                        % (
                            key,
                            flips,
                            max_label_flips,
                            info["false_positives_vs_ref"],
                            info["false_negatives_vs_ref"],
                        )
                    )

    if max_1dp_jump_rate is not None:
        jumps = app.get("decimal_jump_rates") or {}
        if "1dp" not in jumps:
            failures.append("application_metrics.decimal_jump_rates.1dp missing")
        elif float(jumps["1dp"]) > max_1dp_jump_rate:
            failures.append("1dp_jump_rate %.6g > %.6g" % (float(jumps["1dp"]), max_1dp_jump_rate))

    return failures


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a numerical and application-level promotion gate")
    parser.add_argument("report")
    parser.add_argument("--max-abs", type=float, required=True)
    parser.add_argument("--max-rel", type=float, required=True)
    parser.add_argument("--min-cosine", type=float, default=None)
    parser.add_argument(
        "--allow-non-finite",
        action="store_true",
        help="disable strict non-finite (NaN/Inf) rejection",
    )
    parser.add_argument(
        "--max-label-flips",
        type=int,
        default=None,
        help="maximum allowed decision-boundary label flips across reported thresholds (0 = strict zero-flip)",
    )
    parser.add_argument(
        "--max-1dp-jump-rate",
        type=float,
        default=None,
        help="maximum allowed 1-decimal-place rounding jump rate",
    )
    args = parser.parse_args(argv)
    with open(args.report, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    failures = evaluate_gate(
        payload,
        max_abs=args.max_abs,
        max_rel=args.max_rel,
        min_cosine=args.min_cosine,
        require_finite=not args.allow_non_finite,
        max_label_flips=args.max_label_flips,
        max_1dp_jump_rate=args.max_1dp_jump_rate,
    )
    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print("PASS: quality promotion gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
