"""
Episode-based simulator for a centrifugal pump with four degradation modes.

What this is
------------
A deterministic, seeded generator that writes labelled multi-channel telemetry
for a single-stage centrifugal pump. It exists so the dashboard, the diagnostic
rules and the classifier in this repository can be exercised and evaluated on
data whose ground truth is known exactly.

What this is not
----------------
It is **not** a validated hydraulic model and it is **not** real plant data.
Every effect below is an explicitly stated modelling assumption chosen so that
the fault classes are separable for defensible engineering reasons rather than
by an arbitrary offset. Nothing here is fitted to a measured pump.

Modelling assumptions, per fault
--------------------------------
Each fault has a severity ``w`` that rises from 0 at its onset to ``w_max`` at
the end of the episode. Channel effects are expressed as functions of ``w``:

===============  ==========  ============  ======  =========  =======  ========
fault            suction p   discharge p   flow    vibration  current  brg temp
===============  ==========  ============  ======  =========  =======  ========
cavitation       down hard   down, noisy   down    up hard    down     flat
bearing_wear     flat        flat          flat    up smooth  up       up hard
impeller_wear    flat        down hard     down    up slight  down     flat
seal_leakage     flat        down slight   down    flat       flat     flat
===============  ==========  ============  ======  =========  =======  ========

The discriminators the assumptions are built around:

* ``cavitation`` is the only mode that moves **suction** pressure, and the only
  one that raises the *variance* of discharge pressure and vibration rather
  than only their mean (vapour bubbles collapsing produce broadband noise).
* ``bearing_wear`` is the only mode that raises bearing temperature while the
  hydraulic channels stay put; mechanical friction consumes slightly more
  current without changing the delivered duty.
* ``impeller_wear`` degrades the pump curve itself, so discharge pressure and
  flow fall together **and** motor current falls with them (less hydraulic
  work is being done).
* ``seal_leakage`` is modelled as a leak between the pump discharge and the
  flow meter, so the *measured* flow falls while the pump keeps doing close to
  the same work: flow falls much faster than current. The ratio of the flow
  drop to the current drop is what separates it from impeller wear.

Episode structure
-----------------
Each episode is an independent run of the asset: its own duty point, its own
ambient conditions, its own noise realisation and at most one fault. Rows are
tagged with ``episode_id`` so that every train/test split in this repository
can be made episode-aware. Splitting rows at random inside an episode leaks a
fault's signature from train into test; ``modeling.py`` measures how large that
effect is on this dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# --- Duty point and pump curve ---------------------------------------------
# Illustrative single-stage curve: discharge pressure falls with the square of
# flow, p(Q) = SHUTOFF_PSI - CURVE_K * Q^2, calibrated so the rated duty point
# (300 gpm) sits at 120 psi. Not an OEM curve.
SHUTOFF_PSI = 150.0
RATED_FLOW_GPM = 300.0
RATED_PRESSURE_PSI = 120.0
CURVE_K = (SHUTOFF_PSI - RATED_PRESSURE_PSI) / RATED_FLOW_GPM**2

#: Channels written by the simulator, in column order.
CHANNELS = [
    "pressure_psi",
    "suction_pressure_psi",
    "flow_gpm",
    "vibration_mms",
    "motor_current_a",
    "bearing_temp_c",
]

#: Baseline values at the rated duty point.
BASELINE = {
    "suction_pressure_psi": 22.0,
    "vibration_mms": 2.0,
    "motor_current_a": 48.0,
    "bearing_temp_c": 52.0,
}

#: Measurement noise (standard deviation) per channel in healthy operation.
NOISE_SIGMA = {
    "pressure_psi": 1.6,
    "suction_pressure_psi": 0.5,
    "flow_gpm": 4.0,
    "vibration_mms": 0.16,
    "motor_current_a": 0.6,
    "bearing_temp_c": 0.45,
}

#: Fault labels as they appear in the ``status`` column.
FAULT_LABELS = {
    "normal": "Normal",
    "cavitation": "Cavitation",
    "bearing_wear": "Bearing Wear",
    "impeller_wear": "Impeller Wear",
    "seal_leakage": "Seal Leakage",
}
FAULT_KEYS = list(FAULT_LABELS)
#: Faults only, healthy excluded.
DEGRADATION_MODES = [k for k in FAULT_KEYS if k != "normal"]


def curve_pressure(flow_gpm: np.ndarray | float) -> np.ndarray | float:
    """Discharge pressure an undamaged pump would produce at ``flow_gpm``.

    Used both by the simulator and as the reference for the ``curve_residual``
    feature: how far the measured operating point sits below the clean curve.
    """
    return SHUTOFF_PSI - CURVE_K * np.asarray(flow_gpm, dtype=float) ** 2


@dataclass(frozen=True)
class FaultProfile:
    """How one fault's severity translates into channel effects.

    ``ramp_exponent`` shapes the severity curve between onset and the end of
    the episode: below 1 the fault develops quickly then plateaus (a leak),
    above 1 it creeps (wear).
    """

    ramp_exponent: float
    suction_drop_psi: float = 0.0
    pressure_factor: float = 0.0        # fractional loss of developed pressure
    flow_factor: float = 0.0            # fractional loss of *measured* flow
    vibration_rise_mms: float = 0.0
    current_factor: float = 0.0         # signed fractional change in current
    bearing_temp_rise_c: float = 0.0
    pressure_noise_gain: float = 0.0    # extra noise multiplier at w = 1
    vibration_noise_gain: float = 0.0
    burstiness: float = 0.0             # intermittent severity spikes


#: The modelling assumptions of the table in the module docstring, as numbers.
FAULT_PROFILES: dict[str, FaultProfile] = {
    "cavitation": FaultProfile(
        ramp_exponent=1.0,
        suction_drop_psi=12.0,
        pressure_factor=0.10,
        flow_factor=0.06,
        vibration_rise_mms=4.5,
        current_factor=-0.05,
        pressure_noise_gain=4.0,
        vibration_noise_gain=3.5,
        burstiness=0.35,
    ),
    "bearing_wear": FaultProfile(
        ramp_exponent=1.3,
        vibration_rise_mms=5.0,
        current_factor=0.10,
        bearing_temp_rise_c=26.0,
        vibration_noise_gain=0.4,
    ),
    "impeller_wear": FaultProfile(
        ramp_exponent=1.8,
        pressure_factor=0.24,
        flow_factor=0.13,
        vibration_rise_mms=0.9,
        current_factor=-0.18,
    ),
    "seal_leakage": FaultProfile(
        ramp_exponent=0.45,
        pressure_factor=0.05,
        flow_factor=0.26,
        vibration_rise_mms=0.3,
        current_factor=-0.02,
    ),
}


@dataclass
class EpisodeSpec:
    """One run of the asset: a duty point, at most one fault, one seed."""

    episode_id: str
    fault: str
    minutes: int = 360
    duty_flow_gpm: float = RATED_FLOW_GPM
    onset_fraction: float = 0.35
    severity_max: float = 0.85
    seed: int = 0
    start: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2026-01-01 06:00:00"))

    def __post_init__(self) -> None:
        if self.fault not in FAULT_KEYS:
            raise ValueError(f"unknown fault {self.fault!r}; expected one of {FAULT_KEYS}")
        if not 0.0 <= self.onset_fraction < 1.0:
            raise ValueError("onset_fraction must be in [0, 1)")
        if self.minutes < 2:
            raise ValueError("an episode needs at least 2 samples")


def severity_curve(spec: EpisodeSpec, rng: np.random.Generator) -> np.ndarray:
    """Ground-truth severity ``w`` for every sample of an episode.

    Zero before onset, then a shaped ramp to ``severity_max``. Healthy episodes
    are zero throughout.
    """
    n = spec.minutes
    w = np.zeros(n, dtype=float)
    if spec.fault == "normal":
        return w

    onset = int(round(spec.onset_fraction * n))
    onset = min(max(onset, 1), n - 1)
    span = n - onset
    progress = np.arange(span, dtype=float) / max(span - 1, 1)
    profile = FAULT_PROFILES[spec.fault]
    w[onset:] = spec.severity_max * progress**profile.ramp_exponent

    if profile.burstiness:
        # Cavitation is intermittent: short excursions above the trend line.
        bursts = rng.random(n) < 0.06
        w = np.clip(w + bursts * profile.burstiness * w, 0.0, 1.0)
    return w


def _drift(n: int, rng: np.random.Generator, amplitude: float) -> np.ndarray:
    """Slow process drift, so healthy data is not pure independent noise."""
    period = rng.uniform(n / 3.0, n * 1.5)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    return amplitude * np.sin(2.0 * np.pi * np.arange(n) / period + phase)


def simulate_episode(spec: EpisodeSpec) -> pd.DataFrame:
    """Generate one episode as a tidy frame, one row per minute."""
    rng = np.random.default_rng(spec.seed)
    n = spec.minutes
    w = severity_curve(spec, rng)
    profile = FAULT_PROFILES.get(spec.fault)

    # Healthy behaviour: the duty point plus slow drift.
    flow_true = spec.duty_flow_gpm + _drift(n, rng, amplitude=6.0)
    pressure_true = curve_pressure(flow_true)
    suction = np.full(n, BASELINE["suction_pressure_psi"]) + _drift(n, rng, 0.6)
    vibration = np.full(n, BASELINE["vibration_mms"]) + _drift(n, rng, 0.12)
    # Current tracks hydraulic work, which rises with flow at a fixed curve.
    current = BASELINE["motor_current_a"] * (flow_true / RATED_FLOW_GPM) ** 0.6
    bearing = np.full(n, BASELINE["bearing_temp_c"]) + _drift(n, rng, 1.1)

    pressure_noise_scale = np.ones(n)
    vibration_noise_scale = np.ones(n)

    if profile is not None:
        pressure_true = pressure_true * (1.0 - profile.pressure_factor * w)
        flow_measured = flow_true * (1.0 - profile.flow_factor * w)
        suction = suction - profile.suction_drop_psi * w
        vibration = vibration + profile.vibration_rise_mms * w
        current = current * (1.0 + profile.current_factor * w)
        bearing = bearing + profile.bearing_temp_rise_c * w
        pressure_noise_scale = 1.0 + profile.pressure_noise_gain * w
        vibration_noise_scale = 1.0 + profile.vibration_noise_gain * w
    else:
        flow_measured = flow_true

    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(spec.start, periods=n, freq="1min"),
            "pressure_psi": pressure_true
            + rng.normal(0.0, NOISE_SIGMA["pressure_psi"], n) * pressure_noise_scale,
            "suction_pressure_psi": suction
            + rng.normal(0.0, NOISE_SIGMA["suction_pressure_psi"], n),
            "flow_gpm": flow_measured + rng.normal(0.0, NOISE_SIGMA["flow_gpm"], n),
            "vibration_mms": vibration
            + rng.normal(0.0, NOISE_SIGMA["vibration_mms"], n) * vibration_noise_scale,
            "motor_current_a": current + rng.normal(0.0, NOISE_SIGMA["motor_current_a"], n),
            "bearing_temp_c": bearing + rng.normal(0.0, NOISE_SIGMA["bearing_temp_c"], n),
        }
    )
    # Vibration and flow are physically non-negative; noise must not cross zero.
    frame["vibration_mms"] = frame["vibration_mms"].clip(lower=0.05)
    frame["flow_gpm"] = frame["flow_gpm"].clip(lower=0.0)

    # Rounded to three decimals: far finer than any real instrument reports,
    # and it keeps the CSV on disk byte-identical to what this function returns,
    # so the app, the tests and results/ all work from exactly the same numbers.
    frame[CHANNELS] = frame[CHANNELS].round(3)

    frame["episode_id"] = spec.episode_id
    frame["fault"] = spec.fault
    frame["severity"] = np.round(w, 6)
    frame["regime"] = np.where(w > 0.0, "degrading", "healthy")
    frame["duty_flow_gpm"] = round(spec.duty_flow_gpm, 3)
    # ``status`` is the human-facing label the dashboard and the classifier use.
    frame["status"] = np.where(w > 0.0, FAULT_LABELS[spec.fault], FAULT_LABELS["normal"])
    return frame


def default_plan(
    episodes_per_fault: int = 4,
    healthy_episodes: int = 8,
    minutes: int = 360,
    seed: int = 20260101,
) -> list[EpisodeSpec]:
    """The episode plan shipped with the repository.

    Duty point, onset time and final severity vary between episodes so that a
    classifier cannot succeed by memorising absolute sensor values; it has to
    use the relationship between channels.
    """
    rng = np.random.default_rng(seed)
    specs: list[EpisodeSpec] = []
    start = pd.Timestamp("2026-01-01 06:00:00")

    def _add(fault: str, index: int) -> None:
        specs.append(
            EpisodeSpec(
                episode_id=f"{fault}-{index:02d}",
                fault=fault,
                minutes=minutes,
                duty_flow_gpm=float(rng.uniform(265.0, 335.0)),
                onset_fraction=float(rng.uniform(0.25, 0.45)),
                severity_max=float(rng.uniform(0.6, 1.0)),
                seed=int(rng.integers(0, 2**31 - 1)),
                start=start + pd.Timedelta(days=len(specs)),
            )
        )

    for i in range(healthy_episodes):
        _add("normal", i + 1)
    for fault in DEGRADATION_MODES:
        for i in range(episodes_per_fault):
            _add(fault, i + 1)
    return specs


def simulate_dataset(specs: list[EpisodeSpec] | None = None) -> pd.DataFrame:
    """Concatenate every episode of a plan into one frame."""
    specs = specs if specs is not None else default_plan()
    return pd.concat([simulate_episode(s) for s in specs], ignore_index=True)


def main(output_path: str = "data/pump_sensor_data.csv") -> pd.DataFrame:
    """Write the shipped dataset and print a short summary."""
    from pathlib import Path

    frame = simulate_dataset()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

    episodes = frame["episode_id"].nunique()
    print(f"wrote {len(frame):,} rows over {episodes} episodes to {path}")
    print(frame["status"].value_counts().to_string())
    return frame


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    main()
