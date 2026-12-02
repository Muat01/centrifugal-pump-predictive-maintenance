"""Every figure must build, and must not silently drop the data it was given."""

from __future__ import annotations

import pandas as pd
import pytest

import charts
import theme
from pump_core import SENSOR_COLUMNS
from simulator import FAULT_LABELS


@pytest.fixture(scope="module")
def split_table():
    return pd.DataFrame(
        {
            "model": ["majority_baseline", "random_forest"],
            "random_row_split_accuracy": [0.57, 0.97],
            "random_row_split_std": [0.0, 0.01],
            "held_out_episode_accuracy": [0.57, 0.90],
            "held_out_episode_std": [0.01, 0.02],
            "held_out_macro_f1": [0.14, 0.87],
            "optimism_points": [0.0, 6.4],
        }
    )


@pytest.mark.parametrize("channel", SENSOR_COLUMNS)
def test_every_channel_draws_a_trend(feature_frame, channel):
    figure = charts.trend_chart(feature_frame, channel)
    assert figure.data
    assert len(figure.data[0].y) == len(feature_frame)


def test_trend_chart_survives_an_empty_frame(feature_frame):
    figure = charts.trend_chart(feature_frame.iloc[0:0], "pressure_psi")
    assert figure.data


def test_severity_chart_plots_the_ground_truth(feature_frame):
    figure = charts.severity_chart(feature_frame)
    assert len(figure.data[0].y) == len(feature_frame)
    assert figure.layout.yaxis.range == (0, 1.05)


def test_pump_curve_chart_draws_the_curve_and_one_trace_per_class(feature_frame):
    figure = charts.pump_curve_chart(feature_frame)
    names = [trace.name for trace in figure.data]
    assert "reference pump curve" in names
    for status in feature_frame["status"].unique():
        assert status in names


def test_pump_curve_chart_can_highlight_a_reading(feature_frame):
    figure = charts.pump_curve_chart(feature_frame, highlight=feature_frame.iloc[0])
    assert any(trace.name == "selected reading" for trace in figure.data)


def test_split_comparison_draws_both_bars(split_table):
    figure = charts.split_comparison_chart(split_table)
    assert len(figure.data) == 2
    assert figure.layout.barmode == "group"


def test_severity_recall_chart_builds():
    table = pd.DataFrame(
        {
            "severity_band": ["0.00-0.25", "0.25-0.50"],
            "samples": [100, 100],
            "detected": [50, 99],
            "correct_type": [45, 90],
            "recall": [0.5, 0.99],
            "type_accuracy": [0.45, 0.90],
        }
    )
    assert len(charts.severity_recall_chart(table).data) == 2


def test_confusion_chart_normalises_rows_without_dividing_by_zero():
    matrix = pd.DataFrame(
        [[10, 0], [0, 0]],
        index=[FAULT_LABELS["normal"], FAULT_LABELS["cavitation"]],
        columns=[FAULT_LABELS["normal"], FAULT_LABELS["cavitation"]],
    )
    figure = charts.confusion_chart(matrix)
    assert figure.data[0].z.shape == (2, 2)


def test_rules_vs_model_chart_draws_three_metrics():
    table = pd.DataFrame(
        {
            "method": ["threshold_rules", "random_forest_held_out"],
            "accuracy": [0.82, 0.90],
            "fault_recall": [0.60, 0.84],
            "fault_type_accuracy": [0.60, 0.80],
            "false_alarm_rate": [0.0, 0.019],
        }
    )
    assert len(charts.rules_vs_model_chart(table).data) == 3


def test_feature_importance_chart_respects_the_top_n():
    table = pd.DataFrame({"feature": [f"f{i}" for i in range(30)], "importance": range(30, 0, -1)})
    figure = charts.feature_importance_chart(table, top=12)
    assert len(figure.data[0].y) == 12


@pytest.mark.parametrize(
    "health,severity",
    [(95, "HEALTHY"), (70, "ATTENTION"), (20, "CRITICAL")],
)
def test_health_gauge_builds_for_every_severity(health, severity):
    figure = charts.health_gauge(health, severity)
    assert figure.data[0].value == health


def test_class_balance_chart_builds():
    summary = pd.DataFrame(
        {
            "fault": ["normal", "cavitation"],
            "label": ["Normal", "Cavitation"],
            "episodes": [8, 4],
            "samples": [2880, 1440],
            "degrading_samples": [0, 847],
            "mean_severity_max": [0.0, 0.95],
        }
    )
    assert len(charts.class_balance_chart(summary).data) == 2


def test_every_class_has_its_own_colour():
    colours = set(charts.STATUS_COLORS.values())
    assert len(colours) == len(charts.STATUS_COLORS)
    assert set(charts.STATUS_COLORS) == set(FAULT_LABELS.values())


def test_layout_merges_nested_dicts_instead_of_replacing_them():
    """The Plotly pitfall this project has hit before."""
    merged = theme.layout(yaxis=dict(title="x"))
    assert merged["yaxis"]["title"] == "x"
    assert merged["yaxis"]["gridcolor"] == theme.GRID, "the theme must survive an override"


def test_layout_does_not_mutate_the_shared_template():
    theme.layout(height=99, xaxis=dict(title="t"))
    assert "height" not in theme.PLOT_LAYOUT
    assert "title" not in theme.PLOT_LAYOUT["xaxis"]
