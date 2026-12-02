"""The evaluation protocol itself is what these tests guard.

If a future change lets an episode straddle a fold, or lets a label reach the
feature matrix, the reported accuracy stops meaning anything. These tests fail
loudly in that case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import feature_columns, modelling_frame
from modeling import (
    LABEL_ORDER,
    confusion,
    fit_for_app,
    grouped_scores,
    leaky_scores,
    make_model,
    per_class_f1,
    pooled_predictions,
    rule_predictions,
    severity_recall,
)
from simulator import FAULT_LABELS, default_plan, simulate_dataset


@pytest.fixture(scope="module")
def frame():
    """Two episodes per fault so a 2-fold grouped split is possible."""
    specs = default_plan(episodes_per_fault=2, healthy_episodes=4, minutes=150)
    return modelling_frame(simulate_dataset(specs))


@pytest.fixture(scope="module")
def results(frame):
    return grouped_scores(frame, model_name="random_forest", n_splits=2)


def test_make_model_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        make_model("transformer")


@pytest.mark.parametrize("name", ["majority_baseline", "logistic_regression", "random_forest"])
def test_every_named_model_builds_and_fits(frame, name):
    model = make_model(name)
    model.fit(frame[feature_columns(frame)], frame["status"])
    predictions = model.predict(frame[feature_columns(frame)])
    assert set(predictions) <= set(LABEL_ORDER)


def test_no_episode_appears_in_two_folds(results):
    seen: set[str] = set()
    for result in results:
        assert not seen & set(result.test_episodes), "an episode was tested twice"
        seen |= set(result.test_episodes)


def test_every_episode_is_tested_exactly_once(frame, results):
    tested = [episode for result in results for episode in result.test_episodes]
    assert sorted(tested) == sorted(frame["episode_id"].unique())


def test_scaler_is_refitted_inside_the_pipeline():
    """Scaling must live in the pipeline, or the test fold leaks into training."""
    model = make_model("logistic_regression")
    assert model.steps[0][0] == "scale"


def test_the_random_split_scores_higher_than_held_out_episodes(frame):
    """The whole point of the protocol, asserted as a property."""
    leaky = float(np.mean(leaky_scores(frame, "random_forest", n_repeats=2)))
    grouped = float(np.mean([r.accuracy for r in grouped_scores(frame, "random_forest", n_splits=2)]))
    assert leaky > grouped, "a random row split should look better than it is"


def test_the_model_beats_the_majority_baseline(frame):
    baseline = np.mean([r.accuracy for r in grouped_scores(frame, "majority_baseline", n_splits=2)])
    forest = np.mean([r.accuracy for r in grouped_scores(frame, "random_forest", n_splits=2)])
    assert forest > baseline + 0.15


def test_pooled_predictions_cover_every_row(frame, results):
    pooled = pooled_predictions(results)
    assert len(pooled) == len(frame)
    assert set(pooled.columns) == {"episode_id", "severity", "y_true", "y_pred"}


def test_predicted_labels_are_always_known(results):
    pooled = pooled_predictions(results)
    assert set(pooled["y_pred"]) <= set(LABEL_ORDER)


def test_recall_improves_as_severity_rises(results):
    table = severity_recall(pooled_predictions(results))
    assert len(table) >= 2
    assert table["recall"].iloc[-1] >= table["recall"].iloc[0]
    assert ((table["recall"] >= 0) & (table["recall"] <= 1)).all()


def test_severity_recall_handles_an_all_healthy_frame():
    healthy = pd.DataFrame(
        {
            "episode_id": ["a"] * 4,
            "severity": [0.0] * 4,
            "y_true": [FAULT_LABELS["normal"]] * 4,
            "y_pred": [FAULT_LABELS["normal"]] * 4,
        }
    )
    assert severity_recall(healthy).empty


def test_confusion_matrix_is_square_and_totals_the_rows(results):
    pooled = pooled_predictions(results)
    matrix = confusion(pooled)
    assert list(matrix.index) == list(matrix.columns)
    assert matrix.to_numpy().sum() == len(pooled)


def test_per_class_f1_covers_every_class_present(results):
    pooled = pooled_predictions(results)
    table = per_class_f1(pooled)
    assert set(table["status"]) == set(pooled["y_true"].unique())
    assert ((table["f1"] >= 0) & (table["f1"] <= 1)).all()
    assert table["support"].sum() == len(pooled)


def test_rules_raise_no_false_alarms_on_healthy_rows(frame):
    """The rules are the conservative fallback; that is their whole value."""
    predictions = rule_predictions(frame)
    healthy = predictions[predictions["y_true"] == FAULT_LABELS["normal"]]
    false_alarm_rate = (healthy["y_pred"] != FAULT_LABELS["normal"]).mean()
    assert false_alarm_rate < 0.02


def test_rules_catch_severe_degradation(frame):
    predictions = rule_predictions(frame)
    severe = predictions[predictions["severity"] > 0.8]
    assert (severe["y_pred"] != FAULT_LABELS["normal"]).mean() > 0.8


def test_fit_for_app_reports_held_out_numbers_not_training_ones(frame):
    model, metrics = fit_for_app(frame)
    columns = feature_columns(frame)
    training_accuracy = float((model.predict(frame[columns]) == frame["status"]).mean())
    assert metrics["cv_accuracy_mean"] < training_accuracy, (
        "the dashboard metric must come from held-out episodes, not from the fitted data"
    )
    assert metrics["n_episodes"] == frame["episode_id"].nunique()
    assert metrics["n_rows"] == len(frame)


def test_no_label_column_reaches_the_feature_matrix(frame):
    columns = set(feature_columns(frame))
    assert columns.isdisjoint({"status", "fault", "severity", "regime", "duty_flow_gpm", "episode_id"})
