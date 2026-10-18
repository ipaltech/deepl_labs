"""Аналіз збережених прогнозів без CSV та повторного навчання."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from lab2_starter import load_predictions, split_summary, write_json
from threshold import (
    decision_metrics,
    optimal_threshold,
    threshold_candidates,
    validate_inputs,
)
from verification import verify_reference_cases


def validate_saved(saved: dict[str, np.ndarray]) -> None:
    """Reject malformed or overlapping splits before reporting model performance."""
    all_ids = []
    for name in ("train", "validation", "test"):
        labels = saved[f"{name}_y"]
        ids = saved[f"{name}_row_ids"]
        amount = saved[f"{name}_amount"]
        values = saved[f"{name}_scores"] if name != "train" else np.zeros(len(labels))
        validate_inputs(labels, values)
        if len(labels) == 0:
            raise ValueError(f"{name}: empty split.")
        if ids.shape != labels.shape or amount.shape != labels.shape:
            raise ValueError(f"{name}: labels, row IDs and Amount must align.")
        if not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any():
            raise ValueError(f"{name}: row IDs must be nonnegative integers.")
        if not np.isfinite(amount).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name}: invalid Amount or probability.")
        all_ids.append(ids)
    ids = np.concatenate(all_ids)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate row IDs within or across splits.")


def first_errors(saved: dict[str, np.ndarray], threshold: float) -> pd.DataFrame:
    labels = saved["test_y"]
    scores = saved["test_scores"].astype(np.float64)
    predicted = scores >= threshold
    frame = pd.DataFrame(
        {
            "row_id": saved["test_row_ids"],
            "error_type": np.where(predicted, "FP", "FN"),
            "label": labels,
            "score": scores,
            "Amount": saved["test_amount"],
            "distance_to_threshold": np.abs(scores - threshold),
        }
    )
    errors = frame.loc[predicted != labels].sort_values("row_id")
    return pd.concat(
        [errors.loc[errors["error_type"] == kind].head(5) for kind in ("FP", "FN")],
        ignore_index=True,
    )


def error_summary(errors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind in ("FP", "FN"):
        group = errors.loc[errors["error_type"] == kind]
        row = {"error_type": kind, "n": len(group)}
        for column in ("Amount", "distance_to_threshold"):
            for stat in ("min", "median", "max"):
                row[f"{column}_{stat}"] = (
                    getattr(group[column], stat)() if len(group) else None
                )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_validation(
    y: np.ndarray, scores: np.ndarray, comparison: pd.DataFrame, out: Path
) -> float | None:
    fig_roc, ax_roc = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    fig_pr, ax_pr = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    has_both_classes = len(np.unique(y)) == 2
    auc = float(roc_auc_score(y, scores)) if has_both_classes else None
    if has_both_classes:
        fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
        ax_roc.plot(fpr, tpr, label=f"ROC-AUC = {auc:.6f}")
        ax_roc.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    else:
        ax_roc.text(0.5, 0.5, "ROC undefined: only one class", ha="center")
    if np.count_nonzero(y == 1):
        precision, recall, _ = precision_recall_curve(
            y, scores, drop_intermediate=False
        )
        ax_pr.step(recall, precision, where="post", label="PR curve")
        ax_pr.axhline(
            float(np.mean(y)), linestyle="--", color="gray", label="Positive fraction"
        )
    else:
        ax_pr.text(0.5, 0.5, "Recall undefined: no positive labels", ha="center")
    for row in comparison.to_dict("records"):
        label = row["rule"]
        if has_both_classes:
            ax_roc.scatter(
                row["FP"] / (row["FP"] + row["TN"]),
                row["recall"],
                label=label,
                zorder=3,
            )
        if pd.notna(row["precision"]) and pd.notna(row["recall"]):
            ax_pr.scatter(row["recall"], row["precision"], label=label, zorder=3)
    for fig, ax, xlabel, ylabel, name in (
        (
            fig_roc,
            ax_roc,
            "False positive rate",
            "True positive rate",
            "validation_roc.png",
        ),
        (fig_pr, ax_pr, "Recall", "Precision", "validation_pr.png"),
    ):
        ax.set(
            xlabel=xlabel,
            ylabel=ylabel,
            title="Validation",
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.02),
        )
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(
                loc="lower right" if name == "validation_roc.png" else "lower left"
            )
        fig.savefig(out / name, dpi=180)
        plt.close(fig)
    return auc


def run_analysis(directory: Path) -> dict:
    saved = load_predictions(directory)
    checks = verify_reference_cases(directory / "checks")
    validate_saved(saved)
    y, scores = validate_inputs(saved["validation_y"], saved["validation_scores"])
    candidates = threshold_candidates(y, scores)
    threshold = optimal_threshold(candidates)
    candidates.to_csv(directory / "validation_candidates.csv", index=False)
    threshold_json = "+inf" if np.isposinf(threshold) else threshold
    write_json(
        directory / "threshold.json",
        {
            "threshold": threshold_json,
            "selected_on": "validation",
            "rule": "score >= threshold",
            "cost": "10 * FN + FP",
            "tie_break": "largest threshold",
        },
    )
    comparison = pd.DataFrame(
        [
            {"rule": rule, "threshold": value, **decision_metrics(y, scores, value)}
            for rule, value in (("0.5", 0.5), ("t*", threshold), ("+inf", np.inf))
        ]
    )
    comparison.to_csv(directory / "validation_comparison.csv", index=False)
    auc = plot_validation(y, scores, comparison, directory)
    # The test decision uses the already fixed validation threshold, after A/B/C pass.
    test = decision_metrics(saved["test_y"], saved["test_scores"], threshold)
    confusion = pd.DataFrame(
        [[test["TN"], test["FP"]], [test["FN"], test["TP"]]],
        index=[0, 1],
        columns=["predicted_0", "predicted_1"],
    )
    confusion.to_csv(directory / "test_confusion_matrix.csv", index_label="true_class")
    write_json(directory / "test_metrics.json", test)
    errors = first_errors(saved, threshold)
    errors.to_csv(directory / "test_errors.csv", index=False)
    error_stats = error_summary(errors)
    error_stats.to_csv(directory / "test_error_summary.csv", index=False)
    summary = split_summary(saved)
    summary.to_csv(directory / "split_summary.csv", index=False)
    analysis = {
        "validation_roc_auc": auc,
        "roc_auc_undefined_reason": None
        if auc is not None
        else "Validation contains only one class.",
        "validation_candidate_count": len(candidates),
    }
    write_json(directory / "analysis.json", analysis)
    return {
        **analysis,
        "threshold": threshold_json,
        "test": test,
        "verification": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saved", type=Path, required=True, help="Тека зі збереженим predictions.npz"
    )
    args = parser.parse_args()
    try:
        result = run_analysis(args.saved)
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        parser.exit(1, f"Аналіз зупинено: {exc}\n")
    print(
        f"t* = {result['threshold']}; validation ROC-AUC = {result['validation_roc_auc']}"
    )
    print(f"Test: {result['test']}")
    print(f"Таблиці, графіки та метрики: {args.saved.resolve()}")


if __name__ == "__main__":
    main()
