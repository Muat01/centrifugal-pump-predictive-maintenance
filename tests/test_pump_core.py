"""Threshold rules, bands and the health index."""

from __future__ import annotations

import pytest

from pump_core import (
    CHANNEL_LABELS,
    NORMAL_BANDS,
    REFERENCE_VALUES,
    SENSOR_COLUMNS,
    UNITS,
    band_excursions,
    classify_by_rules,
    curve_residual,
    diagnose,
    fallback_status,
    health_index,
    severity_label,
)
from simulator import FAULT_LABELS

HEALTHY = {
    "pressure_psi": 120.0,
    "suction_pressure_psi": 22.0,
    "flow_gpm": 300.0,
    "vibration_mms": 2.0,
    "motor_current_a": 48.0,
    "bearing_temp_c": 52.0,
}


def _with(**changes) -> dict:
    reading = dict(HEALTHY)
    reading.update(changes)
    reading["curve_residual_psi"] = curve_residual(reading["pressure_psi"], reading["flow_gpm"])
    return reading


# --- bands and metadata -----------------------------------------------------
def test_every_reference_value_sits_inside_its_band():
    for channel, reference in REFERENCE_VALUES.items():
        low, high = NORMAL_BANDS[channel]
        assert low <= reference <= high, f"{channel} reference is outside its own band"


def test_every_channel_has_a_band_a_unit_and_a_label():
    for channel in SENSOR_COLUMNS:
        assert channel in NORMAL_BANDS
        assert channel in UNITS
        assert channel in CHANNEL_LABELS


def test_bands_are_ordered():
    for channel, (low, high) in NORMAL_BANDS.items():
        assert low < high, f"{channel} band is inverted"


# --- curve residual ---------------------------------------------------------
def test_residual_is_zero_at_the_rated_duty_point():
    assert curve_residual(120.0, 300.0) == pytest.approx(0.0, abs=1e-9)


def test_residual_is_negative_below_the_curve():
    assert curve_residual(100.0, 300.0) < 0


# --- rules ------------------------------------------------------------------
def test_healthy_reading_classifies_as_normal():
    assert classify_by_rules(_with()) == FAULT_LABELS["normal"]


def test_cavitation_needs_low_suction_pressure():
    cavitating = _with(suction_pressure_psi=13.0, pressure_psi=108.0, vibration_mms=5.5)
    assert classify_by_rules(cavitating) == FAULT_LABELS["cavitation"]


def test_low_suction_alone_is_not_enough_for_cavitation():
    """Suction pressure down but the pump still on its curve is not cavitation."""
    assert classify_by_rules(_with(suction_pressure_psi=13.0)) != FAULT_LABELS["cavitation"]


def test_bearing_wear_needs_heat_and_vibration_together():
    assert classify_by_rules(_with(bearing_temp_c=70.0, vibration_mms=5.4)) == FAULT_LABELS["bearing_wear"]
    assert classify_by_rules(_with(bearing_temp_c=70.0)) != FAULT_LABELS["bearing_wear"]
    assert classify_by_rules(_with(vibration_mms=5.4)) != FAULT_LABELS["bearing_wear"]


def test_impeller_wear_is_pressure_loss_with_current_loss():
    worn = _with(pressure_psi=101.0, flow_gpm=270.0, motor_current_a=41.8)
    assert classify_by_rules(worn) == FAULT_LABELS["impeller_wear"]


def test_seal_leakage_is_pressure_loss_with_current_held():
    leaking = _with(pressure_psi=113.0, flow_gpm=256.0, motor_current_a=48.7)
    assert classify_by_rules(leaking) == FAULT_LABELS["seal_leakage"]


def test_the_two_hydraulic_faults_are_separated_by_current_alone():
    """Same duty point, different current: the rule must flip."""
    base = dict(pressure_psi=105.0, flow_gpm=265.0)
    assert classify_by_rules(_with(**base, motor_current_a=41.0)) == FAULT_LABELS["impeller_wear"]
    assert classify_by_rules(_with(**base, motor_current_a=49.0)) == FAULT_LABELS["seal_leakage"]


def test_rules_return_a_known_label_for_any_reading():
    extreme = _with(pressure_psi=0.0, flow_gpm=1.0, vibration_mms=40.0, bearing_temp_c=200.0)
    assert classify_by_rules(extreme) in set(FAULT_LABELS.values())


def test_zero_flow_does_not_divide_by_zero():
    assert classify_by_rules(_with(flow_gpm=0.0)) in set(FAULT_LABELS.values())


def test_residual_is_computed_when_not_supplied():
    without = {key: value for key, value in _with(pressure_psi=101.0, flow_gpm=270.0, motor_current_a=41.8).items() if key != "curve_residual_psi"}
    assert classify_by_rules(without) == FAULT_LABELS["impeller_wear"]


def test_fallback_status_is_the_rule_classifier():
    reading = _with(bearing_temp_c=70.0, vibration_mms=5.4)
    assert fallback_status(reading) == classify_by_rules(reading)


# --- bands and health -------------------------------------------------------
def test_a_healthy_reading_has_no_excursions():
    assert band_excursions(_with()) == []


def test_an_excursion_reports_channel_direction_and_value():
    found = band_excursions(_with(vibration_mms=9.0))
    assert ("vibration_mms", "above", 9.0) in found


def test_excursions_tolerate_missing_channels():
    assert band_excursions({"vibration_mms": 9.0}) == [("vibration_mms", "above", 9.0)]


def test_health_is_full_for_a_healthy_reading():
    assert health_index(_with(), FAULT_LABELS["normal"]) == 100


def test_health_decreases_as_a_fault_develops():
    scores = [
        health_index(_with(vibration_mms=v, bearing_temp_c=t), FAULT_LABELS["bearing_wear"])
        for v, t in ((2.5, 53.0), (4.0, 60.0), (6.5, 72.0))
    ]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


def test_health_stays_within_zero_and_one_hundred():
    worst = _with(pressure_psi=0.0, flow_gpm=0.0, vibration_mms=90.0, bearing_temp_c=300.0, suction_pressure_psi=-50.0)
    assert 0 <= health_index(worst, FAULT_LABELS["cavitation"]) <= 100
    assert 0 <= health_index(_with(), FAULT_LABELS["normal"]) <= 100


def test_severity_tracks_the_score():
    assert severity_label(95, FAULT_LABELS["normal"]) == "HEALTHY"
    assert severity_label(70, FAULT_LABELS["normal"]) == "ATTENTION"
    assert severity_label(20, FAULT_LABELS["cavitation"]) == "CRITICAL"


def test_a_predicted_fault_is_never_reported_as_healthy():
    """A full-looking reading with a fault prediction must not read HEALTHY."""
    health, severity, _, _ = diagnose(_with(), FAULT_LABELS["seal_leakage"])
    assert severity != "HEALTHY"
    assert health < 100


# --- diagnose ---------------------------------------------------------------
def test_diagnose_without_a_prediction_falls_back_to_the_rules():
    health, severity, observations, actions = diagnose(_with(bearing_temp_c=70.0, vibration_mms=5.4))
    assert severity in {"ATTENTION", "CRITICAL"}
    assert observations and actions


def test_every_fault_has_at_least_one_recommended_check():
    for label in FAULT_LABELS.values():
        _, _, _, actions = diagnose(_with(), label)
        assert actions, f"{label} has no recommended check"


def test_recommended_checks_are_not_repeated():
    _, _, _, actions = diagnose(_with(vibration_mms=9.0), FAULT_LABELS["bearing_wear"])
    assert len(actions) == len(set(actions))


def test_a_healthy_reading_says_so_explicitly():
    _, severity, observations, _ = diagnose(_with(), FAULT_LABELS["normal"])
    assert severity == "HEALTHY"
    assert any("inside its illustrative band" in text for text in observations)


def test_an_excursion_is_named_in_the_observations():
    _, _, observations, _ = diagnose(_with(vibration_mms=9.0), FAULT_LABELS["bearing_wear"])
    assert any("Vibration" in text for text in observations)
