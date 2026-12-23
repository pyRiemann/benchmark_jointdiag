"""house_style 0.2, 2026-12-22: figure style, project palette and small helpers.

Copy this file and ``house.mplstyle`` into the figure folder of a project, next
to its ``palette.py``. Run ``python house_style.py`` for the self-check.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import (
    is_color_like,
    rgb_to_hsv,
    to_hex,
    to_rgb,
    to_rgba,
    to_rgba_array,
)
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation
from numpy.typing import ArrayLike, NDArray

WIDTHS_MM = {"double": 183, "onehalf": 120, "single": 89}

_PAPER_GREYS = {
    "ink": "#1B2633",  # main text, summary lines
    "axes": "#3A4652",
    "notes": "#55606B",  # secondary text
    "ref": "#8C979F",  # reference lines
    "fill": "#CDD5DD",
    "guide": "#EEF1F4",  # row guides, marker edges
}
_REPORT_GREYS = _PAPER_GREYS | {
    "ref": "#55606B",
    "fill": "#BCC5CE",
    "guide": "#D3D9DF",
}

GREYS: dict[str, str] = dict(_PAPER_GREYS)
"""Active neutral colours, updated in place by `use`."""

_mode = "paper"


def contrast(color: str) -> float:
    """Return the WCAG contrast ratio of a colour on white."""
    lin = [
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        for v in to_rgb(color)
    ]
    return 1.05 / (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] + 0.05)


def dark_shade(color: str, min_contrast: float = 4.5) -> str:
    """Darken a colour just enough to be readable as text on white.

    Parameters
    ----------
    color : str
        Any Matplotlib colour.
    min_contrast : float, default 4.5
        WCAG contrast ratio to reach on white.

    Returns
    -------
    str
        Hex colour of the same hue, unchanged if it is already dark enough.
    """
    rgb = to_rgb(color)

    def scaled(k: float) -> str:
        return to_hex([k * v for v in rgb]).upper()

    if contrast(scaled(1.0)) >= min_contrast:
        return scaled(1.0)
    low, high = 0.0, 1.0
    for _ in range(20):
        mid = (low + high) / 2
        low, high = (
            (mid, high)
            if contrast(scaled(mid)) >= min_contrast
            else (low, mid)
        )
    return scaled(low)


def tint(color: str, amount: float = 0.8) -> str:
    """Mix a colour with white; `amount` is the share of white, in [0, 1]."""
    return to_hex([v + (1 - v) * amount for v in to_rgb(color)]).upper()


@dataclass(frozen=True)
class Category:
    """A category that carries colour, with its marker and derived shades."""

    name: str
    color: str
    marker: str

    @property
    def dark(self) -> str:
        """Shade for text."""
        return dark_shade(self.color)

    @property
    def tint(self) -> str:
        """Pale shade for fills and bands."""
        return tint(self.color)


def palette(spec: Mapping[str, tuple[str, str]]) -> dict[str, Category]:
    """Build the project's categories.

    Parameters
    ----------
    spec : mapping of str to (str, str)
        Category name to (colour, marker), in display order.

    Returns
    -------
    dict of str to Category

    Raises
    ------
    ValueError
        If a colour or marker is invalid or used twice.
    """
    out: dict[str, Category] = {}
    for name, (color, marker) in spec.items():
        if not is_color_like(color) or to_rgba(color)[3] == 0:
            raise ValueError(f"{name}: invalid colour {color!r}")
        try:
            MarkerStyle(marker)
        except ValueError:
            raise ValueError(f"{name}: invalid marker {marker!r}") from None
        cat = Category(name, to_hex(color).upper(), marker)
        for other in out.values():
            if cat.color == other.color or cat.marker == other.marker:
                raise ValueError(
                    f"{name}: same colour or marker as {other.name}"
                )
        out[name] = cat
    return out


def use(
    mode: Literal["paper", "report"] = "paper",
    greys: Mapping[str, str] | None = None,
) -> None:
    """Apply the house style.

    Parameters
    ----------
    mode : {"paper", "report"}
        ``"report"`` darkens the light greys for printing; call `hollow` on the
        axes as well.
    greys : mapping, optional
        Project overrides of the neutral roles (see `GREYS`).
    """
    if mode not in ("paper", "report"):
        raise ValueError(f"unknown mode {mode!r}")
    greys = dict(greys or {})
    if unknown := greys.keys() - _PAPER_GREYS.keys():
        raise ValueError(f"unknown grey roles {sorted(unknown)}")
    if plt.get_backend().lower() == "macosx":
        plt.switch_backend("agg")  # its windows round the size to whole pixels
    global _mode
    _mode = mode
    GREYS.update((_REPORT_GREYS if mode == "report" else _PAPER_GREYS) | greys)
    plt.style.use(Path(__file__).with_name("house.mplstyle"))
    plt.rcParams.update(
        {"text.color": GREYS["ink"], "axes.titlecolor": GREYS["ink"]}
    )
    for key in ("axes.labelcolor", "xtick.labelcolor", "ytick.labelcolor"):
        plt.rcParams[key] = GREYS["ink"]
    for key in ("axes.edgecolor", "xtick.color", "ytick.color"):
        plt.rcParams[key] = GREYS["axes"]


def figsize(
    width: Literal["double", "onehalf", "single"] | float, height_mm: float
) -> tuple[float, float]:
    """Return a figure size in inches from a preset or a width in mm."""
    width_mm = WIDTHS_MM[width] if isinstance(width, str) else width
    return width_mm / 25.4, height_mm / 25.4


def panel_label(ax: Axes, letter: str) -> Text:
    """Write a bold panel letter above the top left corner of the axes."""
    return ax.annotate(
        letter,
        (0, 1),
        xytext=(-6, 4),
        xycoords="axes fraction",
        textcoords="offset points",
        ha="right",
        fontsize=9.0,
        fontweight="bold",
    )


def ref_line(
    ax: Axes,
    value: float,
    label: str,
    axis: Literal["x", "y"] = "y",
    where: Literal["start", "end"] = "end",
) -> Line2D:
    """Draw a dashed reference line, labelled just outside the axes.

    Parameters
    ----------
    ax : Axes
    value : float
        Position of the line.
    label : str
        Text; empty to leave the line unlabelled (other panels of a figure).
    axis : {"x", "y"}
        Axis that holds `value`: ``"y"`` gives a horizontal line.
    where : {"start", "end"}
        ``"end"`` is the right or the top; ``"start"`` sits inside the axes, at
        the left or the bottom. The label at the top takes the place of a
        title: with one, use ``"start"``.

    Raises
    ------
    ValueError
        If the axis limits, already fixed, leave the line out.
    """
    style = {"color": GREYS["ref"], "lw": 0.7, "ls": (0, (3, 2)), "zorder": 1}
    end = where == "end"
    if axis == "y":
        line = ax.axhline(value, **style)
        xy, coords = (float(end), value), ax.get_yaxis_transform()
        text = {
            "xytext": (3, 0 if end else 2),
            "va": "center" if end else "bottom",
        }
    else:
        line = ax.axvline(value, **style)
        xy, coords = (value, float(end)), ax.get_xaxis_transform()
        text = {
            "xytext": (0 if end else 3, 2),
            "ha": "center" if end else "left",
        }
    low, high = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    if not low <= value <= high:
        raise ValueError(
            f"{label or 'line'}: {value} is outside [{low}, {high}]"
        )
    if label:
        ax.annotate(
            label,
            xy,
            xycoords=coords,
            textcoords="offset points",
            color=GREYS["notes"],
            fontsize=6.0,
            **text,
        )
    return line


def label_end(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    category: Category,
    bold: bool = False,
) -> Text:
    """Label a point or a line end directly, in the category's dark shade."""
    if any(isinstance(v, Real) and not np.isfinite(v) for v in (x, y)):
        raise ValueError(f"{text}: label position ({x}, {y}) is not finite")
    return ax.annotate(
        text,
        (x, y),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        color=category.dark,
        fontweight="bold" if bold else "normal",
        annotation_clip=False,
    )


def text_legend(
    target: Axes | Figure,
    categories: Iterable[Category],
    with_marker: bool = True,
) -> Legend:
    """Write the category names as a row of coloured words.

    The marker samples are hollow in ``report`` mode. The row wraps when it is
    wider than the target.

    Parameters
    ----------
    target : Axes or Figure
        Axes: just above it, over the title and labels already there, so call
        this last. Figure: at the top left, for several panels; needs the
        constrained layout.
    categories : iterable of Category
    with_marker : bool, default True
        Show each category's marker.
    """
    cats = list(categories)
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=c.marker if with_marker else "",
            color=c.color,
            mfc="none" if _mode == "report" else c.color,
            label=c.name,
        )
        for c in cats
    ]
    if isinstance(target, Axes):
        fig = target.figure
        above = max(0, target.get_tightbbox().y1 - target.bbox.y1) / fig.dpi
        shift = ScaledTranslation(0, above, fig.dpi_scale_trans)
        place = {
            "loc": "lower left",
            "bbox_to_anchor": (0, 1),
            "bbox_transform": target.transAxes + shift,
        }
    else:
        place = {"loc": "outside upper left"}
    for ncols in range(len(cats), 0, -1):
        legend = target.legend(
            handles=handles,
            labelcolor=[c.dark for c in cats],
            ncols=ncols,
            borderaxespad=0.2,
            borderpad=0.2,
            handlelength=1.0 if with_marker else 0.0,
            handletextpad=0.3 if with_marker else 0.0,
            columnspacing=1.2,
            **place,
        )
        if ncols == 1 or legend.get_window_extent().width <= target.bbox.width:
            break
        legend.remove()
    return legend


def n_ticklabels(
    ax: Axes,
    labels: Sequence[str],
    ns: Sequence[int],
    axis: Literal["x", "y"] = "x",
) -> None:
    """Label the existing ticks on two lines, the second one being "n = ..."."""
    text = [f"{label}\nn = {n}" for label, n in zip(labels, ns, strict=True)]
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(text)


def jitter(n: int, width: float, seed: int) -> NDArray[np.float64]:
    """Return `n` reproducible offsets, uniform over a total `width`."""
    return np.random.default_rng(seed).uniform(-width / 2, width / 2, n)


def _is_open(face: ArrayLike) -> bool:
    """Tell whether all the faces are white or transparent."""
    rgba = to_rgba_array(face)
    return bool(np.all((rgba[:, 3] == 0) | (rgba[:, :3] == 1).all(axis=1)))


def hollow(
    ax: Axes, linewidth: float = 0.8, keep: Iterable[Artist] = ()
) -> None:
    """Open the filled markers of the axes, keeping their colour on the edge.

    Bands, bars and markers that are already open are left unchanged.

    Parameters
    ----------
    ax : Axes
    linewidth : float, default 0.8
        Width of the marker edges, in points.
    keep : iterable of Artist
        Scatters and lines to leave filled, for a contrast condition.
    """
    kept = list(keep)
    for points in ax.collections:
        if not isinstance(points, PathCollection) or points in kept:
            continue
        points.update_scalarmappable()  # colour maps are otherwise applied late
        face = points.get_facecolor().copy()
        if not _is_open(face):
            points.set_edgecolor(face)
            points.set_facecolor("none")
            points.set_linewidth(linewidth)
    for line in ax.lines:
        drawn = line.get_marker() not in ("", " ", "None", None)
        if (
            drawn
            and line not in kept
            and not _is_open(line.get_markerfacecolor())
        ):
            line.set_markeredgecolor(line.get_markerfacecolor())
            line.set_markerfacecolor("white")  # hides the line underneath
            line.set_markeredgewidth(linewidth)


def save(
    fig: Figure,
    stem: str | Path,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 600,
) -> list[Path]:
    """Save a figure so that two runs give identical PDF, PNG and SVG files.

    Warns when a title, label or annotation runs past the edge of the page.

    Parameters
    ----------
    fig : Figure
    stem : str or Path
        Output path without extension; its folder is created if needed.
    formats : sequence of str
        File extensions.
    dpi : int, default 600
        Resolution of raster output.

    Returns
    -------
    list of Path
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    undated = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}
    paths = []
    with plt.rc_context({"svg.hashsalt": "house_style"}):
        for ext in formats:
            path = stem.with_name(f"{stem.name}.{ext}")
            fig.savefig(path, dpi=dpi, metadata=undated.get(ext))
            paths.append(path)
    _warn_cut_text(fig)
    return paths


def _warn_cut_text(fig: Figure) -> None:
    """Warn about text past the page edge, tick labels aside."""
    # Matplotlib keeps undrawn tick labels outside the limits: skip them all.
    ticks = {
        id(label)
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        for label in axis.get_ticklabels(which="both")
    }
    fig.draw_without_rendering()  # savefig leaves positions at its own dpi
    page = fig.bbox
    for text in fig.findobj(Text):
        if (
            id(text) in ticks
            or not text.get_visible()
            or not text.get_text().strip()
        ):
            continue
        box = text.get_tightbbox()
        if box is None or not box.width > 0:
            continue
        if min(box.x0, box.y0, page.x1 - box.x1, page.y1 - box.y1) < -1:
            warnings.warn(
                f"cut at the page edge: {text.get_text()!r}", stacklevel=3
            )


def _self_check() -> None:
    """Check the kit; run with ``python house_style.py``."""
    for c in ("#F0E442", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"):
        d = dark_shade(c)
        assert contrast(d) >= 4.5
        assert abs(rgb_to_hsv(to_rgb(c))[0] - rgb_to_hsv(to_rgb(d))[0]) < 0.01
    assert dark_shade("#000000") == "#000000"
    p = palette({"A": ("#E69F00", "o"), "B": ("#0072B2", "s")})
    assert list(p) == ["A", "B"] and p["A"].dark == dark_shade("#E69F00")
    for bad in (("#E69F00", "s"), ("#0072B2", "o"), ("nope", "s")):
        try:
            palette({"A": ("#E69F00", "o"), "B": bad})
        except ValueError as e:
            assert "B" in str(e)
        else:
            raise AssertionError(bad)
    for name, mm in WIDTHS_MM.items():
        assert math.isclose(figsize(name, 50)[0] * 25.4, mm)
    assert list(WIDTHS_MM.values()) == [183, 120, 89]
    use("report")
    assert (GREYS["ref"], GREYS["guide"], GREYS["fill"]) == (
        "#55606B",
        "#D3D9DF",
        "#BCC5CE",
    )
    use("paper", greys={"ink": "#000000"})
    assert GREYS["ink"] == "#000000" and GREYS["ref"] == "#8C979F"
    use("paper")
    assert GREYS["ink"] == "#1B2633" and plt.rcParams["pdf.fonttype"] == 42

    a = p["A"]
    assert np.array_equal(jitter(5, 0.2, 0), jitter(5, 0.2, 0))
    assert np.abs(jitter(100, 0.2, 0)).max() <= 0.1
    fig, ax = plt.subplots(figsize=figsize("single", 50))
    assert math.isclose(fig.get_figwidth() * 25.4, 89)
    pts = ax.scatter([0, 1], [0, 1], color=a.color)
    opened = ax.scatter([0], [1], facecolors="none", edgecolors=a.dark)
    band = ax.fill_between([0, 1], [0, 0], [1, 1], color=a.tint)
    (line,) = ax.plot([0, 1], [1, 0], color=a.color, marker=a.marker)
    before, before_open = (
        band.get_facecolor().copy(),
        opened.get_edgecolor().copy(),
    )
    hollow(ax)
    assert len(pts.get_facecolor()) == 0
    assert to_hex(pts.get_edgecolor()[0]).upper() == a.color
    assert line.get_markerfacecolor() == "white"
    assert np.array_equal(band.get_facecolor(), before)
    assert np.array_equal(opened.get_edgecolor(), before_open)
    assert ref_line(ax, 0.5, "Chance").get_color() == GREYS["ref"]
    assert label_end(ax, 1, 1, "A", a).get_color() == a.dark
    try:
        label_end(ax, 1, float("nan"), "A", a)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN accepted")
    ax.set_xticks([0, 1])
    n_ticklabels(ax, ["u", "v"], [3, 4])
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "u\nn = 3",
        "v\nn = 4",
    ]
    assert [t.get_text() for t in text_legend(ax, p.values()).get_texts()] == [
        "A",
        "B",
    ]
    assert panel_label(ax, "a").get_fontsize() == 9.0
    with TemporaryDirectory() as t:
        formats = ("pdf", "png", "svg")
        one = save(fig, Path(t) / "new/one", formats, dpi=100)
        two = save(fig, Path(t) / "new/two", formats, dpi=100)
        for x, y in zip(one, two, strict=True):
            assert x.read_bytes() == y.read_bytes(), x.suffix
    plt.close(fig)
    _check_edge_cases(p)


def _raises(call: Callable[[], object], word: str = "") -> bool:
    """Tell whether a call raises a ValueError that mentions a word."""
    try:
        call()
    except ValueError as e:
        return word in str(e)
    return False


def _check_edge_cases(p: dict[str, Category]) -> None:
    """Check the inputs that once broke the helpers."""
    a, b = p.values()
    fig, ax = plt.subplots(figsize=figsize("single", 50))
    mapped = ax.scatter([0, 1, 2], [0, 1, 2], c=[1, 2, 3], cmap="viridis")
    white = ax.scatter([0], [1], facecolors="white", edgecolors=a.color)
    kept = ax.scatter([1], [0], color=a.color)
    (white_line,) = ax.plot([0, 1], [0, 1], "o-", mfc="#FFFFFF", mec=a.color)
    ax.plot([0, 1], [1, 1], "o-", color=np.array([0.1, 0.2, 0.3, 1.0]))
    hollow(ax, keep=[kept])
    fig.canvas.draw()
    assert len(np.unique(mapped.get_edgecolor(), axis=0)) == 3, (
        "colour map lost"
    )
    assert to_hex(white.get_edgecolor()[0]).upper() == a.color, (
        "open marker lost"
    )
    assert to_hex(white_line.get_markeredgecolor()).upper() == a.color
    assert to_hex(kept.get_facecolor()[0]).upper() == a.color, "keep ignored"
    label_end(ax, np.datetime64("2026-01-01"), 1, "date", a)
    ax.set_ylim(60, 90)
    assert _raises(lambda: ref_line(ax, 50, "Chance"), "Chance")
    for color, marker in (("none", "s"), ("#0072B2", "circle")):
        assert _raises(lambda c=color, m=marker: palette({"Z": (c, m)}), "Z")
    plt.close(fig)

    many = [
        Category(f"A rather long name {i}", a.color, "o") for i in range(6)
    ]
    fig, axes = plt.subplots(1, 3, figsize=figsize("double", 50))
    axes[0].set_title("Two\nlines")
    legend = text_legend(axes[1], [a, b])
    text_legend(fig, many)
    over_title = text_legend(axes[0], [a, b])
    fig.canvas.draw()
    widths = [ax.get_position().width for ax in axes]
    assert min(widths) > 0.25, f"legend squeezes the panels: {widths}"
    title = axes[0].title if axes[0].get_title() else axes[0]._left_title
    assert (
        over_title.get_window_extent().y0 >= title.get_window_extent().y1 - 1
    )
    assert legend.get_window_extent().x1 <= fig.bbox.x1
    plt.close(fig)

    fig, ax = plt.subplots(figsize=figsize("single", 50))
    ax.set(xlim=(0.3, 0.7), xlabel="x label", title="Short title")
    with (
        TemporaryDirectory() as t,
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        save(fig, Path(t) / "fits", ["png"])
        assert not caught, [str(w.message) for w in caught]
        ax.set_title("A title far too long for its panel " * 4)
        save(fig, Path(t) / "cut", ["png"])
        assert any("A title far too long" in str(w.message) for w in caught)
    plt.close(fig)


if __name__ == "__main__":
    _self_check()
    print("house_style: OK")
