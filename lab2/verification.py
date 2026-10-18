"""Independent small-data oracle and the three reference cases from the assignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from threshold import optimal_threshold, threshold_candidates


REFERENCE_CASES = {
    "A": ([0.9, 0.7, 0.7, 0.4, 0.2, 0.1], [0, 1, 0, 1, 0, 0], 0.4),
    "B": ([0.9, 0.6, 0.3], [0, 0, 0], np.inf),
    "C": ([0.8] + [0.5] * 11 + [0.2], [1, 1] + [0] * 11, 0.8),
}


def brute_force_candidates(y: ArrayLike, scores: ArrayLike) -> pd.DataFrame:
    """Deliberately independent O(n * unique_scores) oracle for small test cases only."""
    labels = list(y)
    values = list(scores)
    rows = []
    for threshold in [float("inf"), *sorted(set(values), reverse=True)]:
        tp = fp = fn = tn = 0
        for label, score in zip(labels, values, strict=True):
            if score >= threshold:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
            elif label == 1:
                fn += 1
            else:
                tn += 1
        rows.append(
            {
                "threshold": threshold,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "C": 10 * fn + fp,
            }
        )
    return pd.DataFrame(rows)


def verify_reference_cases(out: Path | None = None) -> dict:
    """Raise on any discrepancy; persist both algorithms' full reference tables."""
    results = {}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        # Invalidate a previous success before starting a new verification.
        (out / "verification.json").write_text('{"passed": false}\n', encoding="utf-8")
    for name, (scores, labels, expected) in REFERENCE_CASES.items():
        fast = threshold_candidates(labels, scores)
        brute = brute_force_candidates(labels, scores)
        pd.testing.assert_frame_equal(fast, brute, check_exact=True)
        selected = optimal_threshold(fast)
        # The oracle resolves ties itself, without using the production selector.
        oracle_row = min(
            brute.to_dict("records"), key=lambda row: (row["C"], -row["threshold"])
        )
        if selected != expected or selected != oracle_row["threshold"]:
            raise AssertionError(
                f"{name}: incorrect optimum {selected}; expected {expected}"
            )
        results[name] = {
            "passed": True,
            "candidates": len(fast),
            "threshold": "+inf" if np.isposinf(selected) else selected,
            "C": int(fast["C"].min()),
        }
        if out is not None:
            fast.to_csv(out / f"{name}_fast.csv", index=False)
            brute.to_csv(out / f"{name}_brute.csv", index=False)
    summary = {"passed": True, "cases": results}
    if out is not None:
        (out / "verification.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("checks"))
    args = parser.parse_args()
    print(json.dumps(verify_reference_cases(args.out), ensure_ascii=False, indent=2))
