"""Headless Streamlit tests: every page must render without raising.

``AppTest`` runs app.py in-process with no browser, so these catch the failures
that only appear at render time - a bad column name, a chart fed an empty
frame, an exception inside a cached function. They cannot judge how the page
looks; that needs a real browser.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

#: Absolute, so the suite runs from any working directory.
APP = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 180


def _run(page: str | None = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=TIMEOUT)
    app.run()
    if page is not None:
        app.sidebar.radio[0].set_value(page).run()
    return app


@pytest.fixture(scope="module")
def default_app() -> AppTest:
    return _run()


def test_the_app_starts_without_an_exception(default_app):
    assert not default_app.exception


def test_the_sidebar_offers_every_page(default_app):
    from app import PAGES

    assert default_app.sidebar.radio[0].options == PAGES


def test_the_landing_page_is_the_live_monitor(default_app):
    assert not default_app.error
    assert any("Live monitor" in block.value for block in default_app.markdown)


@pytest.mark.parametrize(
    "page",
    ["Live monitor", "Fault signatures", "Model evidence", "Dataset", "Method"],
)
def test_every_page_renders(page):
    app = _run(page)
    assert not app.exception, f"{page} raised"
    assert not app.error, f"{page} reported an error"


def test_the_simulated_data_warning_is_on_the_monitor(default_app):
    assert any("Simulated data" in block.value for block in default_app.markdown)


def test_the_monitor_shows_a_card_for_every_channel(default_app):
    from pump_core import CHANNEL_LABELS

    rendered = " ".join(block.value for block in default_app.markdown)
    for label in CHANNEL_LABELS.values():
        assert label in rendered


def test_moving_the_cursor_changes_the_reading(default_app):
    app = AppTest.from_file(APP, default_timeout=TIMEOUT)
    app.run()
    before = " ".join(block.value for block in app.markdown)
    app.slider[0].set_value(5).run()
    after = " ".join(block.value for block in app.markdown)
    assert before != after
    assert not app.exception


def test_selecting_another_episode_works(default_app):
    app = AppTest.from_file(APP, default_timeout=TIMEOUT)
    app.run()
    options = app.selectbox[0].options
    app.selectbox[0].set_value(options[-1]).run()
    assert not app.exception


def test_manual_override_switches_to_the_rule_classifier():
    app = AppTest.from_file(APP, default_timeout=TIMEOUT)
    app.run()
    app.toggle[0].set_value(True).run()
    assert not app.exception
    rendered = " ".join(block.value for block in app.markdown) + " ".join(
        caption.value for caption in app.caption
    )
    assert "threshold rules" in rendered
    assert "typed, not measured" in rendered


def test_the_evidence_page_states_both_accuracies():
    app = _run("Model evidence")
    rendered = " ".join(block.value for block in app.markdown)
    assert "Random row split" in rendered
    assert "Held-out episodes" in rendered
    assert "Optimism" in rendered


def test_the_method_page_lists_the_limitations():
    app = _run("Method")
    rendered = " ".join(block.value for block in app.markdown)
    assert "The data is simulated" in rendered
    assert "No remaining useful life" in rendered


def test_the_dataset_page_reports_the_episode_count():
    app = _run("Dataset")
    rendered = " ".join(block.value for block in app.markdown)
    assert "Episodes" in rendered
    assert "Raw samples" in rendered
