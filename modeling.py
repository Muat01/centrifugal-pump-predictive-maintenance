"""
Classifier training and an evaluation protocol that does not fool itself.

The point of this module
------------------------
An earlier version of this project reported a single holdout accuracy from a
random row split and left it at that. On episode-structured telemetry that
number is close to meaningless: consecutive minutes of the same fault are
nearly identical, so a random split puts a row's own neighbours in the
training set. The model can then score highly while having learned nothing
that transfers to an asset it has not seen.

Everything here is built to measure that gap rather than hide it:

* :func:`grouped_scores` holds out **whole episodes**. No minute of a test
  episode, and no window statistic computed from one, appears in training.
* :func:`leaky_scores` reproduces the random row split on purpose, so the two
  numbers can be printed side by side.
* :func:`severity_recall` breaks detection recall down by how far the fault had
  progressed, because an average over a whole episode hides the only part that
  matters operationally: whether the fault was caught early.
* A majority-class baseline and the threshold rules from :mod:`pump_core` are
  scored with the same protocol, so "the model works" has something to beat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import feature_columns, modelling_frame
from simulator import FAULT_LABELS

#: Fixed label order for every report and confusion matrix in the project.
LABEL_ORDER = [FAULT_LABELS[key] for key in FAULT_LABELS]

RANDOM_STATE = 42


def make_model(name: str = "random_forest") -> Pipeline:
    """Build one of the named classifiers as a pipeline.

    Scaling is inside the pipeline so it is refitted on each training fold and
    never sees the held-out episodes.
    """
    if name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif name == "logistic_regression":
        estimator = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    elif name == "majority_baseline":
        estimator = DummyClassifier(strategy="most_frequent")
    else:
        raise ValueError(f"unknown model {name!r}")
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


@dataclass
class FoldResult:
    """One held-out fold: what was asked, what came back."""

    fold: int
    test_episodes: tuple[str, ...]
    accuracy: float
    macro_f1: float
    predictions: pd.DataFrame  # columns: episode_id, severity, y_true, y_pred


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    columns = feature_columns(frame)
    return frame[columns], frame["status"], frame["episode_id"]


def grouped_scores(
    frame: pd.DataFrame,
    model_name: str = "random_forest",
    n_splits: int = 4,
) -> list[FoldResult]:
    """Cross-validate with whole episodes held out.

    ``StratifiedGroupKFold`` keeps the class mix of each fold close to the
    dataset's while never splitting an episode across the boundary.
    """
    X, y, groups = _xy(frame)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    results: list[FoldResult] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        model = make_model(model_name)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predicted = model.predict(X.iloc[test_idx])
        truth = y.iloc[test_idx]
        results.append(
            FoldResult(
                fold=fold,
                test_episodes=tuple(sorted(groups.iloc[test_idx].unique())),
                accuracy=float(accuracy_score(truth, predicted)),
                macro_f1=float(f1_score(truth, predicted, average="macro", zero_division=0)),
                predictions=pd.DataFrame(
                    {
                        "episode_id": groups.iloc[test_idx].to_numpy(),
                        "severity": frame["severity"].iloc[test_idx].to_numpy(),
                        "y_true": truth.to_numpy(),
                        "y_pred": predicted,
                    }
                ),
            )
        )
    return results


def leaky_scores(
    frame: pd.DataFrame,
    model_name: str = "random_forest",
    n_repeats: int = 4,
) -> list[float]:
    """Accuracy from a random row split: deliberately optimistic.

    Kept in the repository as the control for the grouped result, not as a
    performance claim. Repeated with different seeds so the comparison is not
    an artefact of one lucky split.
    """
    X, y, _ = _xy(frame)
    accuracies: list[float] = []
    for repeat in range(n_repeats):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE + repeat, stratify=y
        )
        model = make_model(model_name)
        model.fit(X_train, y_train)
        accuracies.append(float(accuracy_score(y_test, model.predict(X_test))))
    return accuracies


def pooled_predictions(results: list[FoldResult]) -> pd.DataFrame:
    """All held-out predictions from a cross-validation run, in one frame."""
    return pd.concat([result.predictions for result in results], ignore_index=True)


def severity_recall(predictions: pd.DataFrame, bins: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.01)) -> pd.DataFrame:
    """Detection recall by how far the fault had progressed.

    A row counts as detected when the prediction is any fault label and the
    truth is a fault; the fault *type* does not have to be right. This answers
    "would the asset have been flagged at all?", which is the question a
    maintenance planner asks first.
    """
    faults = predictions[predictions["y_true"] != FAULT_LABELS["normal"]].copy()
    if faults.empty:
        return pd.DataFrame(columns=["severity_band", "samples", "detected", "recall"])

    faults["flagged"] = faults["y_pred"] != FAULT_LABELS["normal"]
    faults["correct_type"] = faults["y_pred"] == faults["y_true"]
    labels = [f"{low:.2f}-{high:.2f}" for low, high in zip(bins[:-1], bins[1:])]
    faults["severity_band"] = pd.cut(
        faults["severity"], bins=list(bins), labels=labels, right=False, include_lowest=True
    )

    grouped = faults.groupby("severity_band", observed=True).agg(
        samples=("flagged", "size"),
        detected=("flagged", "sum"),
        correct_type=("correct_type", "sum"),
    )
    grouped["recall"] = grouped["detected"] / grouped["samples"]
    grouped["type_accuracy"] = grouped["correct_type"] / grouped["samples"]
    return grouped.reset_index()


def confusion(predictions: pd.DataFrame) -> pd.DataFrame:
    """Confusion matrix over the fixed label order, as a labelled frame."""
    present = [label for label in LABEL_ORDER if label in set(predictions["y_true"]) | set(predictions["y_pred"])]
    matrix = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=present)
    return pd.DataFrame(matrix, index=present, columns=present)


def per_class_f1(predictions: pd.DataFrame) -> pd.DataFrame:
    """F1 per fault class from pooled held-out predictions."""
    present = [label for label in LABEL_ORDER if label in set(predictions["y_true"])]
    scores = f1_score(
        predictions["y_true"], predictions["y_pred"], labels=present, average=None, zero_division=0
    )
    support = predictions["y_true"].value_counts().reindex(present).to_numpy()
    return pd.DataFrame({"status": present, "f1": scores, "support": support})


def rule_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    """Score the threshold rules with the same protocol as the models.

    The rules are fixed, so there is nothing to train and every row can be
    scored at once; the result is directly comparable to the pooled grouped
    predictions of a fitted model.
    """
    from pump_core import classify_by_rules

    predicted = [
        classify_by_rules(row)
        for row in frame[
            [
                "pressure_psi",
                "suction_pressure_psi",
                "flow_gpm",
                "vibration_mms",
                "motor_current_a",
                "bearing_temp_c",
                "curve_residual_psi",
            ]
        ].to_dict("records")
    ]
    return pd.DataFrame(
        {
            "episode_id": frame["episode_id"].to_numpy(),
            "severity": frame["severity"].to_numpy(),
            "y_true": frame["status"].to_numpy(),
            "y_pred": predicted,
        }
    )


def fit_for_app(frame: pd.DataFrame, model_name: str = "random_forest") -> tuple[Pipeline, dict]:
    """Fit on every episode for live use, and report honest held-out numbers.

    The returned model is trained on all available data, which is what a
    dashboard should serve. The metrics beside it come from the grouped
    cross-validation, **not** from the data the final model was fitted on, so
    the dashboard never shows a number the model earned by memorising.
    """
    results = grouped_scores(frame, model_name=model_name)
    pooled = pooled_predictions(results)
    X, y, _ = _xy(frame)
    model = make_model(model_name)
    model.fit(X, y)
    metrics = {
        "cv_accuracy_mean": float(np.mean([r.accuracy for r in results])),
        "cv_accuracy_std": float(np.std([r.accuracy for r in results])),
        "cv_macro_f1_mean": float(np.mean([r.macro_f1 for r in results])),
        "folds": len(results),
        "n_episodes": int(frame["episode_id"].nunique()),
        "n_rows": int(len(frame)),
        "pooled_predictions": pooled,
    }
    return model, metrics


def load_modelling_frame(path: str = "data/pump_sensor_data.csv") -> pd.DataFrame:
    """Read the shipped dataset and build the modelling frame from it."""
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    return modelling_frame(frame)
