"""
Small HTML components for the dashboard.

Every snippet is returned on a single line. Streamlit sends markdown through a
renderer that treats four leading spaces as a code block, so an indented HTML
string renders as source text instead of a card.
"""

from __future__ import annotations

import theme

_SEVERITY_COLOURS = {
    "HEALTHY": theme.EMERALD,
    "ATTENTION": theme.GOLD,
    "CRITICAL": theme.CRITICAL,
}


def header(title: str, subtitle: str) -> str:
    """Page title and one line of context."""
    return f'<div class="mh-title">{title}</div><div class="mh-sub">{subtitle}</div>'


def section(title: str, subtitle: str = "") -> str:
    """Section heading with an optional explanatory line."""
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    return f'<div class="sec-header">{title}</div>{sub}'


def note(text: str) -> str:
    """Gold dashed callout: simulated data, illustrative limits, caveats."""
    return f'<div class="mh-note">{text}</div>'


def kpi(label: str, value: str, unit: str, state: str = "ok", footnote: str = "") -> str:
    """Compact metric card. ``state`` is one of ok, warn, alarm."""
    colour = {"ok": theme.EMERALD, "warn": theme.GOLD, "alarm": theme.CRITICAL}[state]
    foot = f'<div class="kpi-foot">{footnote}</div>' if footnote else ""
    return (
        f'<div class="mh-card kpi-card"><div class="mh-label">{label}</div>'
        f'<div class="kpi-value" style="color:{colour}">{value}'
        f'<span class="kpi-unit">{unit}</span></div>{foot}</div>'
    )


def severity_badge(severity: str, status: str) -> str:
    """Severity pill plus the predicted class."""
    colour = _SEVERITY_COLOURS.get(severity, theme.INK_SOFT)
    return (
        f'<div class="mh-card"><div class="mh-label">Indicated condition</div>'
        f'<div class="sev-row"><span class="sev-pill" style="background:{colour}1f;'
        f'color:{colour};border:1px solid {colour}55">{severity}</span>'
        f'<span class="sev-status">{status}</span></div></div>'
    )


def bullet_card(title: str, items: list[str]) -> str:
    """Titled card holding a short list."""
    body = "".join(f"<li>{item}</li>" for item in items)
    return f'<div class="mh-card"><div class="mh-label">{title}</div><ul class="mh-list">{body}</ul></div>'


def stat_row(pairs: list[tuple[str, str]]) -> str:
    """Inline label/value pairs, for dataset and model summaries."""
    cells = "".join(
        f'<div class="stat-cell"><div class="mh-label">{label}</div>'
        f'<div class="stat-value">{value}</div></div>'
        for label, value in pairs
    )
    return f'<div class="stat-row">{cells}</div>'


#: Extra CSS for the components above, appended to ``theme.CSS`` by the app.
EXTRA_CSS = f"""
<style>
.kpi-card {{ padding: 12px 14px; margin-bottom: 8px; }}
.kpi-value {{ font-family: {theme.FONT_MONO}; font-size: 1.45rem; font-weight: 700; line-height: 1.25; }}
.kpi-unit {{ font-size: 0.72rem; color: {theme.INK_MUTED}; margin-left: 5px; font-weight: 500; }}
.kpi-foot {{ font-size: 0.7rem; color: {theme.INK_MUTED}; margin-top: 3px; }}
.sev-row {{ display: flex; align-items: center; gap: 10px; margin-top: 6px; }}
.sev-pill {{ font-family: {theme.FONT_MONO}; font-size: 0.72rem; letter-spacing: 0.1em; padding: 4px 10px; border-radius: 999px; }}
.sev-status {{ color: {theme.INK}; font-weight: 600; font-size: 0.95rem; }}
.mh-list {{ margin: 8px 0 0 0; padding-left: 18px; color: {theme.INK_SOFT}; font-size: 0.84rem; line-height: 1.6; }}
.mh-list li {{ margin-bottom: 5px; }}
.stat-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }}
.stat-cell {{ background: {theme.SURFACE}; border: 1px solid {theme.LINE}; border-radius: 12px; padding: 10px 14px; min-width: 120px; flex: 1; }}
.stat-value {{ font-family: {theme.FONT_MONO}; font-size: 1.05rem; font-weight: 700; color: {theme.INK}; margin-top: 3px; }}
</style>
"""
