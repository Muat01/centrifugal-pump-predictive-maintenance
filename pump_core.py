"""
Operating bands, status rule and diagnostic scoring for the pump dashboard.

Kept free of Streamlit so the engineering logic can be unit tested on its own:
the dashboard imports these functions and only draws the result.

The bands are illustrative values for a portfolio demonstration. Confirm them
against the pump curve, OEM limits, process conditions and the site alarm
philosophy before using any of this on a real asset.
"""

from __future__ import annotations

import numpy as np

SENSOR_COLUMNS = ["pressure_psi", "flow_gpm", "vibration_mms"]
REQUIRED_COLUMNS = ["timestamp", *SENSOR_COLUMNS, "status"]

# Illustrative operating bands for this portfolio demo. Confirm against the
# pump curve, OEM limits, process conditions, and site alarm philosophy.
NORMAL_BANDS = {
    "pressure_psi": (100.0, 140.0),
    "flow_gpm": (240.0, 360.0),
    "vibration_mms": (0.0, 4.5),
}
REFERENCE_VALUES = {
    "pressure_psi": 120.0,
    "flow_gpm": 300.0,
    "vibration_mms": 2.0,
}
FEATURE_NAMES = SENSOR_COLUMNS


def fallback_status(values: dict[str, float]) -> str:
    """Conservative threshold fallback for demo use when ML cannot be trained."""
    pressure = values["pressure_psi"]
    flow = values["flow_gpm"]
    vibration = values["vibration_mms"]
    if (
        pressure < NORMAL_BANDS["pressure_psi"][0]
        or pressure > NORMAL_BANDS["pressure_psi"][1]
        or flow < NORMAL_BANDS["flow_gpm"][0]
        or flow > NORMAL_BANDS["flow_gpm"][1]
        or vibration > NORMAL_BANDS["vibration_mms"][1]
        or vibration < NORMAL_BANDS["vibration_mms"][0]
    ):
        return "Leakage"
    return "Normal"


def diagnose(values: dict[str, float], predicted_status: str) -> tuple[int, str, list[str], list[str]]:
    """Return illustrative health score, severity, observations and actions."""
    pressure = values["pressure_psi"]
    flow = values["flow_gpm"]
    vibration = values["vibration_mms"]
    observations: list[str] = []
    actions: list[str] = []
    penalty = 0

    p_lo, p_hi = NORMAL_BANDS["pressure_psi"]
    f_lo, f_hi = NORMAL_BANDS["flow_gpm"]
    v_lo, v_hi = NORMAL_BANDS["vibration_mms"]

    if pressure < p_lo:
        observations.append("Discharge pressure is below the illustrative operating band.")
        actions.append("Check suction supply, priming, suction strainer restriction, and discharge pressure transmitter.")
        penalty += min(25, int((p_lo - pressure) * 0.8) + 8)
    elif pressure > p_hi:
        observations.append("Discharge pressure is above the illustrative operating band.")
        actions.append("Verify valve position, downstream restriction, pressure transmitter calibration, and pump operating point.")
        penalty += min(20, int((pressure - p_hi) * 0.5) + 6)

    if flow < f_lo:
        observations.append("Flow is below the illustrative operating band.")
        actions.append("Inspect for suction blockage, closed valves, impeller wear, or a flow-meter issue; compare against the pump curve.")
        penalty += min(25, int((f_lo - flow) * 0.12) + 7)
    elif flow > f_hi:
        observations.append("Flow is above the illustrative operating band.")
        actions.append("Confirm process demand, valve lineup, and flow-meter scaling; verify the pump is not operating outside its intended range.")
        penalty += min(18, int((flow - f_hi) * 0.08) + 5)

    if vibration > v_hi:
        observations.append("Vibration exceeds the illustrative high-vibration threshold.")
        actions.append("Inspect coupling alignment, bearing condition, looseness, cavitation, and foundation bolts; trend vibration by frequency if available.")
        penalty += min(35, int((vibration - v_hi) * 7) + 12)
    elif vibration > 3.0:
        observations.append("Vibration is elevated relative to the 2.0 mm/s reference.")
        actions.append("Trend vibration and inspect alignment, lubrication, mounting, and potential cavitation at the next safe opportunity.")
        penalty += 8

    if predicted_status == "Leakage":
        observations.append("The asset classifier indicates a Leakage condition.")
        actions.append("Inspect seals, flanges, drains, and connected piping for leakage; follow site isolation and permit procedures before physical inspection.")
        penalty += 18

    if not observations:
        observations.append("All displayed sensor values are within the configured illustrative operating bands.")
        actions.append("Continue routine monitoring and compare trends with the pump OEM limits and site baseline.")

    health = int(np.clip(100 - penalty, 0, 100))
    if health >= 80 and predicted_status == "Normal":
        severity = "HEALTHY"
    elif health >= 55:
        severity = "ATTENTION"
    else:
        severity = "CRITICAL"
    # Deduplicate repeated actions while preserving order.
    actions = list(dict.fromkeys(actions))
    return health, severity, observations, actions
