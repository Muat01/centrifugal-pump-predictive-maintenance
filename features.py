"""
Feature construction for the pump classifier.

Two rules are enforced here, and both exist to keep the evaluation honest:

1. **Every window statistic is computed inside one episode.** A rolling mean
   that reaches across an episode boundary mixes two different runs of the
   asset, which inflates accuracy and could never happen in a live system.
2. **No feature is measured against the episode's own healthy start.** It is
   tempting to express each reading as a deviation from the first hour of its
   own episode, but a model fed that is told where the onset is. Deviation is
   instead expressed against the *pump curve*, which a real installation also
   has, so the feature survives a change of duty point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulator import CHANNELS, curve_pressure

#: Rolling window, in samples (the dataset is sampled once per minute).
WINDOW = 15

#: Channels whose rolling mean and standard deviation are used.
_STAT_CHANNELS = [
    "pressure_psi",
    "flow_gpm",
    "vibration_mms",
    "motor_current_a",
    "bearing_temp_c",
    "suction_pressure_psi",
]

#: Channels whose short-term trend (slope per hour) is used.
_SLOPE_CHANNELS = ["pressure_psi", "vibration_mms", "bearing_temp_c", "flow_gpm"]


def derived_channels(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the two physically motivated ratios the rules also rely on.

    ``curve_residual_psi``
        Measured discharge pressure minus the pressure a clean pump would
        develop at the measured flow. Near zero in healthy operation at any
        duty point; negative once the pump stops making its curve.
    ``specific_current_a_per_gpm``
        Motor current per unit of *delivered* flow. Rises when the pump is
        drawing current without delivering (leakage, mechanical drag) and is
        close to flat when the whole hydraulic end degrades together.
    """
    out = frame.copy()
    out["curve_residual_psi"] = out["pressure_psi"] - curve_pressure(out["flow_gpm"])
    out["specific_current_a_per_gpm"] = out["motor_current_a"] / out["flow_gpm"].replace(0.0, np.nan)
    return out


def _slope_per_hour(series: pd.Series, window: int) -> pd.Series:
    """Least-squares slope over a trailing window, in units per hour."""
    x = np.arange(window, dtype=float)
    x_centred = x - x.mean()
    denominator = float((x_centred**2).sum())

    def _fit(values: np.ndarray) -> float:
        return float(np.dot(values - values.mean(), x_centred) / denominator)

    # Samples are one minute apart, so a per-sample slope is 60x per hour.
    return series.rolling(window, min_periods=window).apply(_fit, raw=True) * 60.0


def build_features(frame: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Return ``frame`` with derived channels and per-episode window statistics.

    Rows at the start of each episode, where the window is not yet full, carry
    NaN in the window columns; callers drop them so no value is imputed from a
    neighbouring episode.
    """
    if "episode_id" not in frame.columns:
        raise ValueError("features require an 'episode_id' column to group by")

    out = derived_channels(frame).sort_values(["episode_id", "timestamp"]).reset_index(drop=True)
    grouped = out.groupby("episode_id", sort=False)

    for channel in _STAT_CHANNELS:
        rolled = grouped[channel].rolling(window, min_periods=window)
        out[f"{channel}_mean{window}"] = rolled.mean().reset_index(level=0, drop=True)
        out[f"{channel}_std{window}"] = rolled.std().reset_index(level=0, drop=True)

    for channel in _SLOPE_CHANNELS:
        out[f"{channel}_slope{window}"] = grouped[channel].transform(
            lambda s: _slope_per_hour(s, window)
        )

    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Names of the model input columns present in ``frame``, in a fixed order."""
    base = [*CHANNELS, "curve_residual_psi", "specific_current_a_per_gpm"]
    derived = [
        column
        for column in frame.columns
        if column.endswith((f"_mean{WINDOW}", f"_std{WINDOW}", f"_slope{WINDOW}"))
    ]
    return [column for column in [*base, *sorted(derived)] if column in frame.columns]


def modelling_frame(frame: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Features with incomplete windows removed, ready for fitting."""
    built = build_features(frame, window=window)
    return built.dropna(subset=feature_columns(built)).reset_index(drop=True)
