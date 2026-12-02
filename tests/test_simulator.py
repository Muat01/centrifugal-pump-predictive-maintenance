"""The simulator must be reproducible, physically sane, and actually separable."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simulator import (
    BASELINE,
    CHANNELS,
    DEGRADATION_MODES,
    FAULT_LABELS,
    RATED_FLOW_GPM,
    RATED_PRESSURE_PSI,
    SHUTOFF_PSI,
    EpisodeSpec,
    curve_pressure,
    default_plan,
    severity_curve,
    simulate_episode,
)


def test_curve_passes_through_the_rated_duty_point():
    assert curve_pressure(RATED_FLOW_GPM) == pytest.approx(RATED_PRESSURE_PSI)
    assert curve_pressure(0.0) == pytest.approx(SHUTOFF_PSI)


def test_curve_falls_monotonically_with_flow():
    flows = np.linspace(0, 400, 50)
    pressures = curve_pressure(flows)
    assert np.all(np.diff(pressures) < 0)


def test_same_seed_gives_identical_output():
    spec = EpisodeSpec(episode_id="e", fault="cavitation", minutes=60, seed=7)
    first = simulate_episode(spec)
    second = simulate_episode(spec)
    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_give_different_noise():
    a = simulate_episode(EpisodeSpec(episode_id="a", fault="normal", minutes=60, seed=1))
    b = simulate_episode(EpisodeSpec(episode_id="b", fault="normal", minutes=60, seed=2))
    assert not np.allclose(a["pressure_psi"], b["pressure_psi"])


def test_unknown_fault_is_rejected():
    with pytest.raises(ValueError, match="unknown fault"):
        EpisodeSpec(episode_id="e", fault="gearbox_wear")


def test_onset_fraction_must_be_a_fraction():
    with pytest.raises(ValueError, match="onset_fraction"):
        EpisodeSpec(episode_id="e", fault="normal", onset_fraction=1.0)


def test_healthy_episodes_carry_no_severity():
    frame = simulate_episode(EpisodeSpec(episode_id="h", fault="normal", minutes=120, seed=3))
    assert (frame["severity"] == 0).all()
    assert (frame["status"] == FAULT_LABELS["normal"]).all()
    assert (frame["regime"] == "healthy").all()


@pytest.mark.parametrize("fault", DEGRADATION_MODES)
def test_severity_is_zero_before_onset_then_rises(fault):
    spec = EpisodeSpec(episode_id="e", fault=fault, minutes=200, onset_fraction=0.4, seed=11)
    w = severity_curve(spec, np.random.default_rng(spec.seed))
    onset = int(0.4 * 200)
    assert (w[:onset] == 0).all()
    assert w[-1] > 0
    assert w.max() <= 1.0


@pytest.mark.parametrize("fault", DEGRADATION_MODES)
def test_every_fault_label_appears_after_onset(fault):
    frame = simulate_episode(EpisodeSpec(episode_id="e", fault=fault, minutes=200, seed=5))
    assert set(frame["status"]) == {FAULT_LABELS["normal"], FAULT_LABELS[fault]}


def test_channels_stay_physically_possible(raw_dataset):
    assert (raw_dataset["vibration_mms"] > 0).all()
    assert (raw_dataset["flow_gpm"] >= 0).all()
    assert (raw_dataset["motor_current_a"] > 0).all()
    assert raw_dataset[CHANNELS].notna().all().all()


def test_only_cavitation_moves_suction_pressure(raw_dataset):
    """Suction pressure is the discriminator the rules depend on."""
    late = raw_dataset[raw_dataset["severity"] > 0.5]
    healthy_mean = raw_dataset[raw_dataset["fault"] == "normal"]["suction_pressure_psi"].mean()
    by_fault = late.groupby("fault")["suction_pressure_psi"].mean()
    assert by_fault["cavitation"] < healthy_mean - 5.0
    for fault in ("bearing_wear", "impeller_wear", "seal_leakage"):
        assert abs(by_fault[fault] - healthy_mean) < 1.0


def test_only_bearing_wear_heats_the_bearing(raw_dataset):
    late = raw_dataset[raw_dataset["severity"] > 0.5]
    healthy_mean = raw_dataset[raw_dataset["fault"] == "normal"]["bearing_temp_c"].mean()
    by_fault = late.groupby("fault")["bearing_temp_c"].mean()
    assert by_fault["bearing_wear"] > healthy_mean + 10.0
    for fault in ("cavitation", "impeller_wear", "seal_leakage"):
        assert abs(by_fault[fault] - healthy_mean) < 1.5


def test_impeller_wear_drops_current_and_seal_leakage_does_not(raw_dataset):
    """The pair that separates the two hydraulic-end faults."""
    late = raw_dataset[raw_dataset["severity"] > 0.5]
    healthy_mean = raw_dataset[raw_dataset["fault"] == "normal"]["motor_current_a"].mean()
    by_fault = late.groupby("fault")["motor_current_a"].mean()
    assert by_fault["impeller_wear"] < healthy_mean - 3.0
    assert by_fault["seal_leakage"] > healthy_mean - 1.0


def test_cavitation_raises_variance_not_only_level(raw_dataset):
    late = raw_dataset[raw_dataset["severity"] > 0.5]
    healthy_std = raw_dataset[raw_dataset["fault"] == "normal"]["pressure_psi"].std()
    cavitation_std = late[late["fault"] == "cavitation"]["pressure_psi"].std()
    assert cavitation_std > healthy_std


def test_default_plan_varies_the_duty_point():
    specs = default_plan()
    duties = {round(spec.duty_flow_gpm, 3) for spec in specs}
    assert len(duties) == len(specs), "every episode should have its own duty point"
    assert all(265.0 <= spec.duty_flow_gpm <= 335.0 for spec in specs)


def test_default_plan_covers_every_class():
    faults = {spec.fault for spec in default_plan()}
    assert faults == set(FAULT_LABELS)


def test_episode_ids_are_unique(raw_dataset):
    counts = raw_dataset.groupby("episode_id")["fault"].nunique()
    assert (counts == 1).all(), "an episode must hold exactly one fault"


def test_timestamps_increase_inside_every_episode(raw_dataset):
    for _, group in raw_dataset.groupby("episode_id"):
        assert group["timestamp"].is_monotonic_increasing


def test_baseline_is_recovered_in_healthy_operation(raw_dataset):
    healthy = raw_dataset[raw_dataset["fault"] == "normal"]
    assert healthy["vibration_mms"].mean() == pytest.approx(BASELINE["vibration_mms"], abs=0.15)
    assert healthy["bearing_temp_c"].mean() == pytest.approx(BASELINE["bearing_temp_c"], abs=1.0)
