"""Small matplotlib helpers to show saved figures side by side (used by the demo notebook)."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.constants import COLORS, DISPLAY_NAMES


def prediction_tag(row) -> tuple[str, str]:
    """Text and colour of the predicted subtype of a row of the prediction table (`pred`, `<subtype>_proba`)."""
    name = DISPLAY_NAMES.get(row.pred, row.pred)
    return f"Predicted: {name} ({row[row.pred + '_proba']:.2f})", COLORS[row.pred]


def add_tags(axes: list[Axes], tags: list[tuple[str, str]]) -> None:
    """Write a coloured (text, colour) tag under the first axes, one per tag."""
    for ax, (text, colour) in zip(axes, tags):
        ax.text(0.5, -0.02, text, color=colour, transform=ax.transAxes, ha="center", va="top", fontweight="bold")


def add_legend(fig: Figure, labels: list[str]) -> None:
    """Legend of the colours of `labels` (keys of COLORS) at the bottom of the figure."""
    fig.legend(
        handles=[Patch(color=COLORS[k], label=DISPLAY_NAMES.get(k, k)) for k in labels],
        loc="lower center", ncol=len(labels), frameon=False,
    )


def show_images(
    paths: list[Path], titles: list[str], tags: list[tuple[str, str]] = (), size: float = 4.5, legend: list[str] = (),
) -> None:
    """Images side by side, a title each, coloured tags under the first ones and an optional legend of colours."""
    fig, axs = plt.subplots(1, len(paths), figsize=(size * len(paths), size), squeeze=False)
    for ax, path, title in zip(axs[0], paths, titles):
        ax.imshow(plt.imread(path))
        ax.set_title(title, fontweight="bold")
        ax.axis("off")
    add_tags(axs[0], tags)
    if legend:
        add_legend(fig, legend)
    plt.tight_layout(rect=(0, 0.08 if legend else 0, 1, 1))
