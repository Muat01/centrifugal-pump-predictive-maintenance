"""
Run the evaluation and write every number the README quotes to results/.

Nothing in the README is typed by hand: each table here is written to a CSV and
the README cites it. Re-running this script regenerates all of them, so a
claim that no longer holds becomes visible instead of quietly ageing.

Usage::

    python experiments.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import WINDOW, feature_columns, modelling_frame
from modeling import (
    LABEL_ORDER,
    confusion,
    grouped_scores,
    leaky_scores,
    per_class_f1,
    pooled_predictions,
    rule_predictions,
    severity_recall,
)
from simulator import FAULT_LABELS, simulate_dataset

RESULTS_DIR = Path("results")
MODELS = ["majority_baseline", "logistic_regression", "random_forest"]


def _write(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS_DIR / name, index=False)
    print(f"  -> results/{name}  ({len(frame)} rows)")
    return frame


def dataset_summary(raw: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """One row per fault: episodes, samples, and what the channels do."""
    rows = []
    for fault, group in raw.groupby("fault"):
        degrading = group[group["severity"] > 0]
        rows.append(
            {
                "fault": fault,
                "label": FAULT_LABELS[fault],
                "episodes": group["episode_id"].nunique(),
                "samples": len(group),
                "degrading_samples": len(degrading),
                "mean_severity_max": round(
                    float(group.groupby("episode_id")["severity"].max().mean()), 3
                ),
            }
        )
    summary = pd.DataFrame(rows).sort_values("fault").reset_index(drop=True)
    summary.attrs["note"] = (
        f"{len(raw):,} raw samples, {len(frame):,} after dropping incomplete "
        f"{WINDOW}-sample windows"
    )
    return summary


def leakage_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """The headline table: random row split against held-out episodes."""
    rows = []
    for name in MODELS:
        grouped = grouped_scores(frame, model_name=name)
        leaky = leaky_scores(frame, model_name=name)
        grouped_accuracy = [result.accuracy for result in grouped]
        rows.append(
            {
                "model": name,
                "random_row_split_accuracy": round(float(np.mean(leaky)), 4),
                "random_row_split_std": round(float(np.std(leaky)), 4),
                "held_out_episode_accuracy": round(float(np.mean(grouped_accuracy)), 4),
                "held_out_episode_std": round(float(np.std(grouped_accuracy)), 4),
                "held_out_macro_f1": round(float(np.mean([r.macro_f1 for r in grouped])), 4),
                "optimism_points": round(
                    float(np.mean(leaky) - np.mean(grouped_accuracy)) * 100, 2
                ),
            }
        )
    return pd.DataFrame(rows)


def rules_vs_model(frame: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """Threshold rules and the fitted model, scored the same way."""
    rules = rule_predictions(frame)
    rows = []
    for name, predictions in (("threshold_rules", rules), ("random_forest_held_out", pooled)):
        faults = predictions[predictions["y_true"] != FAULT_LABELS["normal"]]
        healthy = predictions[predictions["y_true"] == FAULT_LABELS["normal"]]
        rows.append(
            {
                "method": name,
                "accuracy": round(float((predictions["y_pred"] == predictions["y_true"]).mean()), 4),
                "fault_recall": round(
                    float((faults["y_pred"] != FAULT_LABELS["normal"]).mean()), 4
                ),
                "fault_type_accuracy": round(float((faults["y_pred"] == faults["y_true"]).mean()), 4),
                "false_alarm_rate": round(
                    float((healthy["y_pred"] != FAULT_LABELS["normal"]).mean()), 4
                ),
            }
        )
    return pd.DataFrame(rows)


def earliness(predictions: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """How long after onset each fault is first flagged, per episode.

    Reported as the fraction of the degradation window that had already
    elapsed when the first fault prediction appeared. Episodes that are never
    flagged are counted and excluded from the mean rather than scored as 1.0.
    """
    merged = predictions.merge(
        raw[["episode_id", "timestamp", "severity", "fault"]].assign(
            row=raw.groupby("episode_id").cumcount()
        ),
        on=["episode_id", "severity"],
        how="left",
        suffixes=("", "_raw"),
    )
    rows = []
    for fault_label, group in predictions[
        predictions["y_true"] != FAULT_LABELS["normal"]
    ].groupby("y_true"):
        per_episode = []
        missed = 0
        for _, episode in group.groupby("episode_id"):
            episode = episode.sort_values("severity")
            flagged = episode[episode["y_pred"] != FAULT_LABELS["normal"]]
            if flagged.empty:
                missed += 1
                continue
            per_episode.append(float(flagged["severity"].min()))
        rows.append(
            {
                "fault": fault_label,
                "episodes": group["episode_id"].nunique(),
                "never_flagged": missed,
                "mean_severity_at_first_flag": round(float(np.mean(per_episode)), 3)
                if per_episode
                else None,
            }
        )
    del merged
    return pd.DataFrame(rows)


def feature_importance(frame: pd.DataFrame) -> pd.DataFrame:
    """Permutation-free importance from one forest fitted on all episodes.

    Impurity importance is biased toward high-cardinality features, so this is
    read as a rough ordering only, not as evidence about the physics.
    """
    from modeling import make_model

    columns = feature_columns(frame)
    model = make_model("random_forest")
    model.fit(frame[columns], frame["status"])
    importances = model.named_steps["model"].feature_importances_
    return (
        pd.DataFrame({"feature": columns, "importance": importances.round(5)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def main() -> dict:
    print("1/7  simulating episodes")
    raw = simulate_dataset()
    Path("data").mkdir(exist_ok=True)
    raw.to_csv("data/pump_sensor_data.csv", index=False)
    print(f"  -> data/pump_sensor_data.csv ({len(raw):,} rows)")

    print("2/7  building features")
    frame = modelling_frame(raw)
    print(f"  -> {len(frame):,} rows, {len(feature_columns(frame))} features")

    print("3/7  dataset summary")
    summary = _write(dataset_summary(raw, frame), "dataset_summary.csv")

    print("4/7  split comparison (this fits several models, give it a minute)")
    leakage = _write(leakage_comparison(frame), "split_comparison.csv")

    print("5/7  held-out predictions for the random forest")
    results = grouped_scores(frame, model_name="random_forest")
    pooled = pooled_predictions(results)
    _write(confusion(pooled).reset_index().rename(columns={"index": "true_status"}),
           "confusion_matrix.csv")
    _write(per_class_f1(pooled), "per_class_f1.csv")
    _write(severity_recall(pooled), "severity_recall.csv")
    _write(earliness(pooled, raw), "detection_earliness.csv")

    print("6/7  rules against the model")
    comparison = _write(rules_vs_model(frame, pooled), "rules_vs_model.csv")

    print("7/7  feature importance")
    _write(feature_importance(frame), "feature_importance.csv")

    headline = {
        "rows_raw": int(len(raw)),
        "rows_modelled": int(len(frame)),
        "episodes": int(raw["episode_id"].nunique()),
        "features": int(len(feature_columns(frame))),
        "classes": LABEL_ORDER,
        "random_forest_random_row_accuracy": float(
            leakage.loc[leakage.model == "random_forest", "random_row_split_accuracy"].iloc[0]
        ),
        "random_forest_held_out_accuracy": float(
            leakage.loc[leakage.model == "random_forest", "held_out_episode_accuracy"].iloc[0]
        ),
        "optimism_points": float(
            leakage.loc[leakage.model == "random_forest", "optimism_points"].iloc[0]
        ),
        "majority_baseline_held_out": float(
            leakage.loc[leakage.model == "majority_baseline", "held_out_episode_accuracy"].iloc[0]
        ),
        "rule_fault_recall": float(
            comparison.loc[comparison.method == "threshold_rules", "fault_recall"].iloc[0]
        ),
        "model_fault_recall": float(
            comparison.loc[comparison.method == "random_forest_held_out", "fault_recall"].iloc[0]
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "headline.json").write_text(json.dumps(headline, indent=2) + "\n")
    print("  -> results/headline.json")
    print("\nheadline:")
    for key, value in headline.items():
        print(f"  {key}: {value}")
    return headline


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    main()
