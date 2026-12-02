"""
Export the README figures to docs/ from the tables in results/.

Every figure is built by ``charts.py``, the same code the dashboard uses, so a
picture in the README cannot drift from what the app shows. Run
``experiments.py`` first: this script reads results/ and never recomputes a
number.

Usage::

    python make_docs.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import charts
import theme
from features import modelling_frame

DOCS_DIR = Path("docs")
RESULTS_DIR = Path("results")
DATA_PATH = Path("data/pump_sensor_data.csv")
WIDTH, HEIGHT, SCALE = 1100, 520, 2


def _save(figure, name: str, height: int | None = None) -> None:
    """Export one figure with an opaque dark background and a padded margin.

    In the app the figures sit on the page's own surface, so they are built
    transparent. A transparent PNG embedded in a README is rendered against
    whatever background the reader's GitHub theme uses, and light text on white
    disappears. Exports therefore get the surface painted in.
    """
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target = DOCS_DIR / name
    figure.update_layout(
        paper_bgcolor=theme.GROUND,
        plot_bgcolor=theme.GROUND,
        margin=dict(l=70, r=40, t=64, b=84),
        title=dict(x=0.012, xanchor="left", y=0.965, yanchor="top"),
        font=dict(color=theme.INK_SOFT),
    )
    figure.write_image(str(target), width=WIDTH, height=height or HEIGHT, scale=SCALE)
    print(f"  -> {target}")


def _read(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    if not path.exists():
        raise SystemExit(f"missing {path}. Run `python experiments.py` first.")
    return pd.read_csv(path)


def main() -> None:
    if not DATA_PATH.exists():
        raise SystemExit(f"missing {DATA_PATH}. Run `python simulator.py` first.")

    print("reading telemetry")
    raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    frame = modelling_frame(raw)

    print("exporting figures")
    _save(charts.split_comparison_chart(_read("split_comparison.csv")), "01-split-comparison.png")
    _save(charts.pump_curve_chart(frame), "02-pump-curve.png", height=560)
    _save(charts.severity_recall_chart(_read("severity_recall.csv")), "03-severity-recall.png")
    _save(
        charts.confusion_chart(_read("confusion_matrix.csv").set_index("true_status")),
        "04-confusion-matrix.png",
        height=560,
    )
    _save(charts.rules_vs_model_chart(_read("rules_vs_model.csv")), "05-rules-vs-model.png")
    _save(charts.feature_importance_chart(_read("feature_importance.csv")), "06-feature-importance.png", height=560)
    _save(charts.class_balance_chart(_read("dataset_summary.csv")), "07-dataset.png")

    # One worked episode: the channels and the ground-truth severity beneath.
    episode_id = sorted(frame[frame["fault"] == "cavitation"]["episode_id"].unique())[0]
    episode = frame[frame["episode_id"] == episode_id]
    _save(charts.trend_chart(episode, "vibration_mms"), "08-episode-vibration.png", height=320)
    _save(charts.severity_chart(episode), "09-episode-severity.png", height=300)

    print(f"\n{len(list(DOCS_DIR.glob('*.png')))} figures in {DOCS_DIR}/")


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    main()
