"""
Operating bands, threshold diagnostics and health scoring for the pump.

Deliberately free of Streamlit and of scikit-learn, so the engineering logic can
be unit tested on its own and scored against the classifier on equal terms. The
dashboard imports these functions and only draws the result.

All limits below are **illustrative values for a portfolio demonstration**.
Confirm every one of them against the pump curve, the OEM limits, the process
conditions and the site alarm philosophy before using any of this on a real
asset. ISO 10816 / ISO 20816 give vibration severity zones by machine class;
the 4.5 mm/s used here is in the region those standards place the boundary for
a small pump set on a rigid foundation, but the real boundary depends on the
machine class and mounting and has to be read from the standard.

The rules encode the same four signatures the simulator is built around, and
they are intentionally conservative: each one waits until a channel has clearly
left its normal envelope. That makes them trustworthy but late, which is
exactly the trade-off the evaluation in :mod:`modeling` quantifies.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from simulator import FAULT_LABELS, curve_pressure

#: Raw channels the dashboard shows and the rules read.
SENSOR_COLUMNS = [
    "pressure_psi",
    "suction_pressure_psi",
    "flow_gpm",
    "vibration_mms",
    "motor_current_a",
    "bearing_temp_c",
]
#: Minimum columns a CSV must have to be accepted by the dashboard.
REQUIRED_COLUMNS = ["timestamp", *SENSOR_COLUMNS, "status"]
#: Columns that make the episode-aware views available; optional.
EPISODE_COLUMNS = ["episode_id", "fault", "severity", "regime"]

#: Illustrative normal envelope per channel, as (low, high).
NORMAL_BANDS: dict[str, tuple[float, float]] = {
    "pressure_psi": (105.0, 135.0),
    "suction_pressure_psi": (19.0, 26.0),
    "flow_gpm": (255.0, 345.0),
    "vibration_mms": (0.0, 4.5),
    "motor_current_a": (43.0, 53.0),
    "bearing_temp_c": (45.0, 58.0),
}

#: Reference reading at the rated duty point, drawn on the trend charts.
REFERENCE_VALUES: dict[str, float] = {
    "pressure_psi": 120.0,
    "suction_pressure_psi": 22.0,
    "flow_gpm": 300.0,
    "vibration_mms": 2.0,
    "motor_current_a": 48.0,
    "bearing_temp_c": 52.0,
}

#: Display units, for axis titles and KPI cards.
UNITS: dict[str, str] = {
    "pressure_psi": "psi",
    "suction_pressure_psi": "psi",
    "flow_gpm": "gpm",
    "vibration_mms": "mm/s",
    "motor_current_a": "A",
    "bearing_temp_c": "°C",
}

#: Human-readable channel names.
CHANNEL_LABELS: dict[str, str] = {
    "pressure_psi": "Discharge pressure",
    "suction_pressure_psi": "Suction pressure",
    "flow_gpm": "Flow",
    "vibration_mms": "Vibration velocity",
    "motor_current_a": "Motor current",
    "bearing_temp_c": "Bearing temperature",
}

# --- Rule thresholds --------------------------------------------------------
# Each value sits outside the 2nd-98th percentile of the healthy data in
# data/pump_sensor_data.csv, so a healthy reading does not trip a rule by noise
# alone. They are not universal pump limits.
SUCTION_LOW_PSI = 19.0            # below this, suspect NPSH margin loss
VIBRATION_ELEVATED_MMS = 2.8      # above the healthy envelope, below the alarm
VIBRATION_ALARM_MMS = 4.5         # illustrative high-vibration alarm
BEARING_WARM_C = 55.0             # above the healthy envelope
CURVE_RESIDUAL_LOW_PSI = -6.0     # pump no longer making its curve
CURRENT_LOW_A = 44.5              # less hydraulic work being done
SPECIFIC_CURRENT_HIGH = 0.175     # current per delivered gpm

#: What each fault signature means in words, used by the diagnostic panel.
SIGNATURE_NOTES: dict[str, str] = {
    "Cavitation": (
        "Suction pressure has fallen below its normal envelope while discharge "
        "pressure sits under the pump curve and vibration is both higher and "
        "noisier. That combination points to loss of NPSH margin."
    ),
    "Bearing Wear": (
        "Vibration and bearing temperature have risen together while the "
        "hydraulic channels stay on the curve. Mechanical drag, not a "
        "hydraulic problem."
    ),
    "Impeller Wear": (
        "Discharge pressure and flow have fallen together and motor current "
        "has fallen with them. The pump is doing less hydraulic work, which "
        "is what a worn impeller or wear ring looks like."
    ),
    "Seal Leakage": (
        "Measured flow has dropped while motor current has held, so current "
        "per delivered gpm is up. Fluid appears to be leaving between the "
        "pump discharge and the flow meter."
    ),
}

#: Recommended checks per fault. Engineering checks, not instructions to act.
RECOMMENDED_CHECKS: dict[str, list[str]] = {
    "Cavitation": [
        "Check suction line restriction, strainer differential and suction valve position.",
        "Confirm available NPSH against the pump's required NPSH at the current duty point.",
        "Check liquid temperature and vapour pressure, and the suction vessel level.",
    ],
    "Bearing Wear": [
        "Check lubrication condition, level and interval against the OEM schedule.",
        "Take a frequency-domain vibration reading and look for bearing defect frequencies.",
        "Check coupling alignment, soft foot, hold-down bolts and the bearing temperature element.",
    ],
    "Impeller Wear": [
        "Compare the measured duty point with the certified pump curve.",
        "Plan a casing inspection for impeller and wear-ring clearance at the next outage.",
        "Check the discharge pressure transmitter and flow meter calibration before concluding wear.",
    ],
    "Seal Leakage": [
        "Inspect the mechanical seal, flanges, drains and the piping between discharge and the meter.",
        "Follow site isolation and permit procedures before any physical inspection.",
        "Confirm the flow meter reading against an independent measurement.",
    ],
    "Normal": [
        "Continue routine monitoring and compare trends against the site baseline.",
    ],
}


def curve_residual(pressure_psi: float, flow_gpm: float) -> float:
    """Measured discharge pressure minus the clean-curve pressure at that flow."""
    return float(pressure_psi) - float(curve_pressure(flow_gpm))


def _residual_of(values: Mapping[str, float]) -> float:
    """Read the residual from the row, or compute it if it is not there."""
    residual = values.get("curve_residual_psi")
    if residual is None or (isinstance(residual, float) and np.isnan(residual)):
        return curve_residual(values["pressure_psi"], values["flow_gpm"])
    return float(residual)


def classify_by_rules(values: Mapping[str, float]) -> str:
    """Classify one reading from the threshold signatures.

    Ordered most specific first: suction pressure is unique to cavitation, and
    bearing temperature is unique to bearing wear, so those are tested before
    the two hydraulic-end faults, which share a depressed curve residual and
    are separated by what the motor current does.

    Returns one of the labels in :data:`simulator.FAULT_LABELS`.
    """
    suction = float(values["suction_pressure_psi"])
    vibration = float(values["vibration_mms"])
    bearing = float(values["bearing_temp_c"])
    current = float(values["motor_current_a"])
    flow = float(values["flow_gpm"])
    residual = _residual_of(values)
    specific_current = current / flow if flow > 0 else float("inf")

    if suction < SUCTION_LOW_PSI and residual < -4.0:
        return FAULT_LABELS["cavitation"]
    if bearing > BEARING_WARM_C and vibration > VIBRATION_ELEVATED_MMS:
        return FAULT_LABELS["bearing_wear"]
    if residual < CURVE_RESIDUAL_LOW_PSI:
        if current < CURRENT_LOW_A:
            return FAULT_LABELS["impeller_wear"]
        if specific_current > SPECIFIC_CURRENT_HIGH:
            return FAULT_LABELS["seal_leakage"]
    return FAULT_LABELS["normal"]


def band_excursions(values: Mapping[str, float]) -> list[tuple[str, str, float]]:
    """Channels outside their illustrative band, as (channel, direction, value)."""
    out: list[tuple[str, str, float]] = []
    for channel, (low, high) in NORMAL_BANDS.items():
        if channel not in values:
            continue
        value = float(values[channel])
        if np.isnan(value):
            continue
        if value < low:
            out.append((channel, "below", value))
        elif value > high:
            out.append((channel, "above", value))
    return out


def health_index(values: Mapping[str, float], predicted_status: str) -> int:
    """Illustrative 0-100 health score. A demo heuristic, not a reliability metric.

    Built from distance outside the illustrative bands plus a penalty for the
    predicted fault class, so it falls as degradation progresses. It carries no
    calibrated meaning: an 80 is not "80% of life remaining".
    """
    penalty = 0.0
    for channel, direction, value in band_excursions(values):
        low, high = NORMAL_BANDS[channel]
        span = max(high - low, 1e-6)
        distance = (low - value) / span if direction == "below" else (value - high) / span
        penalty += min(30.0, 8.0 + 45.0 * distance)

    vibration = float(values.get("vibration_mms", 0.0))
    if VIBRATION_ELEVATED_MMS < vibration <= VIBRATION_ALARM_MMS:
        penalty += 8.0

    if predicted_status != FAULT_LABELS["normal"]:
        penalty += 18.0

    return int(np.clip(100.0 - penalty, 0, 100))


def severity_label(health: int, predicted_status: str) -> str:
    """Three-step severity from the health score and the predicted class."""
    if health >= 80 and predicted_status == FAULT_LABELS["normal"]:
        return "HEALTHY"
    if health >= 55:
        return "ATTENTION"
    return "CRITICAL"


def diagnose(
    values: Mapping[str, float], predicted_status: str | None = None
) -> tuple[int, str, list[str], list[str]]:
    """Health score, severity, observations and recommended checks for a reading.

    ``predicted_status`` is the classifier's label when a model is available.
    When it is omitted the threshold rules supply it, so the diagnostic panel
    works with no model at all.
    """
    status = predicted_status or classify_by_rules(values)
    health = health_index(values, status)
    severity = severity_label(health, status)

    observations: list[str] = []
    for channel, direction, value in band_excursions(values):
        low, high = NORMAL_BANDS[channel]
        limit = low if direction == "below" else high
        observations.append(
            f"{CHANNEL_LABELS.get(channel, channel)} is {direction} the illustrative band "
            f"({value:.1f} vs {limit:.1f} {UNITS.get(channel, '')}).".strip()
        )

    residual = _residual_of(values)
    if residual < CURVE_RESIDUAL_LOW_PSI:
        observations.append(
            f"The duty point sits {abs(residual):.1f} psi below the reference pump curve."
        )

    if status != FAULT_LABELS["normal"]:
        observations.append(SIGNATURE_NOTES.get(status, f"Indicated condition: {status}."))
    elif not observations:
        observations.append(
            "Every displayed channel is inside its illustrative band and the duty "
            "point is on the reference curve."
        )

    actions = list(dict.fromkeys(RECOMMENDED_CHECKS.get(status, RECOMMENDED_CHECKS["Normal"])))
    return health, severity, observations, actions


def fallback_status(values: Mapping[str, float]) -> str:
    """Backwards-compatible alias for :func:`classify_by_rules`.

    Kept so that notebooks and older snippets written against v1 of this
    project keep working.
    """
    return classify_by_rules(values)
