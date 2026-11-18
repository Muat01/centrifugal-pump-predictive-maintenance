"""Unit tests for the pump status rule and diagnostic scoring."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pump_core import NORMAL_BANDS, REFERENCE_VALUES, SENSOR_COLUMNS, diagnose, fallback_status  # noqa: E402

HEALTHY = {"pressure_psi": 120.0, "flow_gpm": 300.0, "vibration_mms": 2.0}


def reading(**overrides):
    return {**HEALTHY, **overrides}


# ─── Bands ───────────────────────────────────────────────────────────────────

def test_reference_values_sit_inside_their_bands():
    for name in SENSOR_COLUMNS:
        low, high = NORMAL_BANDS[name]
        assert low <= REFERENCE_VALUES[name] <= high, name


def test_bands_are_ordered():
    for name, (low, high) in NORMAL_BANDS.items():
        assert low < high, name


# ─── Threshold rule ──────────────────────────────────────────────────────────

def test_a_reading_inside_every_band_is_normal():
    assert fallback_status(HEALTHY) == "Normal"


@pytest.mark.parametrize("field, value", [
    ("pressure_psi", 99.0),    # below band
    ("pressure_psi", 141.0),   # above band
    ("flow_gpm", 239.0),
    ("flow_gpm", 361.0),
    ("vibration_mms", 4.6),
])
def test_a_reading_outside_any_band_is_flagged(field, value):
    assert fallback_status(reading(**{field: value})) == "Leakage"


def test_the_band_edges_themselves_count_as_normal():
    for name, (low, high) in NORMAL_BANDS.items():
        assert fallback_status(reading(**{name: low})) == "Normal", name
        assert fallback_status(reading(**{name: high})) == "Normal", name


# ─── Diagnosis ───────────────────────────────────────────────────────────────

def test_a_healthy_pump_scores_full_health_and_says_so():
    health, severity, observations, actions = diagnose(HEALTHY, "Normal")
    assert health == 100
    assert severity == "HEALTHY"
    assert len(observations) == 1 and "within" in observations[0]
    assert actions, "even a healthy asset gets a next step"


def test_health_falls_further_the_further_a_sensor_drifts():
    mild = diagnose(reading(vibration_mms=5.0), "Normal")[0]
    worse = diagnose(reading(vibration_mms=8.0), "Normal")[0]
    assert 0 <= worse < mild < 100


def test_health_is_never_negative_under_a_pile_of_faults():
    health, severity, _, _ = diagnose(
        reading(pressure_psi=10.0, flow_gpm=10.0, vibration_mms=40.0), "Leakage"
    )
    assert health == 0
    assert severity == "CRITICAL"


@pytest.mark.parametrize("values, predicted, expected", [
    (HEALTHY, "Normal", "HEALTHY"),
    (reading(vibration_mms=3.5), "Normal", "HEALTHY"),      # elevated but minor
    (reading(vibration_mms=6.0), "Normal", "ATTENTION"),
    (reading(vibration_mms=9.0, flow_gpm=200.0), "Leakage", "CRITICAL"),
])
def test_severity_follows_the_health_score(values, predicted, expected):
    assert diagnose(values, predicted)[1] == expected


def test_a_healthy_reading_with_a_leakage_prediction_is_not_called_healthy():
    # The classifier disagreeing with the sensors is itself worth reporting.
    health, severity, observations, _ = diagnose(HEALTHY, "Leakage")
    assert severity != "HEALTHY"
    assert any("classifier" in o.lower() for o in observations)


def test_every_observation_comes_with_an_action():
    for values in (reading(pressure_psi=80.0), reading(flow_gpm=400.0), reading(vibration_mms=7.0)):
        _, _, observations, actions = diagnose(values, "Normal")
        assert observations and actions


def test_actions_are_not_repeated():
    _, _, _, actions = diagnose(reading(pressure_psi=60.0, flow_gpm=120.0, vibration_mms=12.0), "Leakage")
    assert len(actions) == len(set(actions))


def test_low_and_high_readings_give_different_advice():
    _, _, low_obs, _ = diagnose(reading(flow_gpm=200.0), "Normal")
    _, _, high_obs, _ = diagnose(reading(flow_gpm=400.0), "Normal")
    assert low_obs != high_obs
    assert any("below" in o for o in low_obs)
    assert any("above" in o for o in high_obs)
