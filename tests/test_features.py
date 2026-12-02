"""Feature construction must not leak across episode boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import WINDOW, build_features, derived_channels, feature_columns, modelling_frame
from simulator import EpisodeSpec, curve_pressure, simulate_dataset, simulate_episode


def test_curve_residual_is_near_zero_in_healthy_operation():
    frame = simulate_episode(EpisodeSpec(episode_id="h", fault="normal", minutes=300, seed=4))
    residual = derived_channels(frame)["curve_residual_psi"]
    assert abs(residual.mean()) < 1.0


def test_curve_residual_is_negative_once_the_pump_stops_making_head():
    frame = simulate_episode(EpisodeSpec(episode_id="w", fault="impeller_wear", minutes=300, seed=4))
    late = derived_channels(frame)
    late = late[late["severity"] > 0.6]
    assert late["curve_residual_psi"].mean() < -8.0


def test_specific_current_rises_with_a_leak():
    leak = derived_channels(simulate_episode(EpisodeSpec(episode_id="l", fault="seal_leakage", minutes=300, seed=6)))
    healthy = derived_channels(simulate_episode(EpisodeSpec(episode_id="h", fault="normal", minutes=300, seed=6)))
    assert leak[leak["severity"] > 0.6]["specific_current_a_per_gpm"].mean() > (
        healthy["specific_current_a_per_gpm"].mean()
    )


def test_features_require_an_episode_column():
    frame = simulate_episode(EpisodeSpec(episode_id="e", fault="normal", minutes=40, seed=1))
    with pytest.raises(ValueError, match="episode_id"):
        build_features(frame.drop(columns=["episode_id"]))


def test_window_statistics_never_cross_an_episode_boundary():
    """The decisive test: a rolling mean must restart at each new episode.

    Two episodes with very different duty points are concatenated. If the
    window reached backwards across the join, the first full window of the
    second episode would be pulled toward the first episode's level.
    """
    low = simulate_episode(EpisodeSpec(episode_id="low", fault="normal", minutes=60, duty_flow_gpm=270.0, seed=1))
    high = simulate_episode(EpisodeSpec(episode_id="high", fault="normal", minutes=60, duty_flow_gpm=330.0, seed=2))
    built = build_features(pd.concat([low, high], ignore_index=True))

    second = built[built["episode_id"] == "high"].reset_index(drop=True)
    # The first WINDOW-1 rows of an episode cannot have a full window.
    assert second[f"flow_gpm_mean{WINDOW}"].iloc[: WINDOW - 1].isna().all()

    first_full = second[f"flow_gpm_mean{WINDOW}"].iloc[WINDOW - 1]
    own_window_mean = second["flow_gpm"].iloc[:WINDOW].mean()
    assert first_full == pytest.approx(own_window_mean)


def test_incomplete_windows_are_dropped_not_imputed():
    frame = simulate_dataset(
        [
            EpisodeSpec(episode_id="a", fault="normal", minutes=50, seed=1),
            EpisodeSpec(episode_id="b", fault="cavitation", minutes=50, seed=2),
        ]
    )
    built = modelling_frame(frame)
    assert built[feature_columns(built)].notna().all().all()
    # Two episodes, each losing WINDOW-1 rows at the start.
    assert len(built) == 100 - 2 * (WINDOW - 1)


def test_slope_is_zero_for_a_flat_signal():
    flat = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=40, freq="1min"),
            "episode_id": "flat",
            "pressure_psi": 120.0,
            "suction_pressure_psi": 22.0,
            "flow_gpm": 300.0,
            "vibration_mms": 2.0,
            "motor_current_a": 48.0,
            "bearing_temp_c": 52.0,
        }
    )
    built = build_features(flat)
    assert built[f"vibration_mms_slope{WINDOW}"].dropna().abs().max() < 1e-9


def test_slope_recovers_a_known_ramp():
    """One unit per minute is 60 units per hour."""
    ramp = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=40, freq="1min"),
            "episode_id": "ramp",
            "pressure_psi": 120.0,
            "suction_pressure_psi": 22.0,
            "flow_gpm": 300.0,
            "vibration_mms": np.arange(40, dtype=float),
            "motor_current_a": 48.0,
            "bearing_temp_c": 52.0,
        }
    )
    built = build_features(ramp)
    assert built[f"vibration_mms_slope{WINDOW}"].dropna().iloc[0] == pytest.approx(60.0)


def test_feature_columns_are_stable_and_exclude_labels(feature_frame):
    columns = feature_columns(feature_frame)
    assert columns == feature_columns(feature_frame), "ordering must be deterministic"
    for leak in ("severity", "fault", "status", "regime", "episode_id", "duty_flow_gpm"):
        assert leak not in columns, f"{leak} would hand the answer to the model"


def test_rows_stay_sorted_within_each_episode(feature_frame):
    for _, group in feature_frame.groupby("episode_id"):
        assert group["timestamp"].is_monotonic_increasing
