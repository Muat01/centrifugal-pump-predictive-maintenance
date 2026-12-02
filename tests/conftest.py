"""Shared fixtures. Built once per session: the simulator is deterministic."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from features import modelling_frame  # noqa: E402
from simulator import default_plan, simulate_dataset  # noqa: E402


@pytest.fixture(scope="session")
def raw_dataset():
    """The shipped episode plan, generated in memory."""
    return simulate_dataset()


@pytest.fixture(scope="session")
def small_dataset():
    """A fast plan: one episode per fault, short, for tests that only need shape."""
    specs = [s for s in default_plan(episodes_per_fault=1, healthy_episodes=2, minutes=90)]
    return simulate_dataset(specs)


@pytest.fixture(scope="session")
def feature_frame(small_dataset):
    return modelling_frame(small_dataset)
