"""Consistent matplotlib style and figure saving (``results/figures/<name>.png``, 200 dpi, tight bbox)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

from .paths import figures_dir

GROUP_COLORS = {
    "Text": "#4C72B0", "Keyword risk": "#DD8452", "Flagged terms": "#DD8452", "Financial": "#55A868",
    "Temporal": "#8172B3", "Text properties": "#937860", "Institutional": "#C44E52", "Engagement": "#55A868",
    "Completeness": "#8172B3", "Org type": "#C44E52", "Access level": "#DA8BC3", "Other": "#8C8C8C",
}
"""Fixed colours per feature group so SHAP-share figures are comparable across studies."""

CLASS_COLORS = {0: "#8C8C8C", 1: "#C44E52"}
"""Negative / positive class colours."""

STYLE = {
    "figure.figsize": (7, 4.5), "figure.dpi": 100, "savefig.dpi": 200,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
}


def set_style() -> None:
    """Apply the shared rcParams (call once at the top of a notebook)."""
    matplotlib.rcParams.update(STYLE)


def savefig(fig, name: str, dpi: int = 200, close: bool = False) -> Path:
    """Save ``fig`` to ``results/figures/<name>.png`` (dpi 200, ``bbox_inches="tight"``) and return the path."""
    p = figures_dir() / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)
    return p
