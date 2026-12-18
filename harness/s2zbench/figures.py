"""Report figures: warm-time ECDFs, start-up phase bars, and regime shares by idle gap.

numbers.json v5 holds E2-E4 only outside its pilot section (E0 is left out, E1 is a pilot), so the
figures draw only confirmatory-arm data; the regime figure also names the arms it draws,
constants.CONFIRMATORY_ARMS, so a pilot row could never enter it.

Why it is built this way: matplotlib is imported inside render() and drawn on the Agg canvas, so
importing this module costs nothing and the key-holding driver never loads matplotlib at all
(ARCHITECTURE principle 5). Every figure is written as SVG and PDF with fixed metadata and a fixed
SVG hash salt, so re-rendering the same numbers gives byte-identical files that diff cleanly.

Design rules, from the data-viz method the project follows:
- colours are validated categorical slots, assigned in a fixed order to an entity (a GPU, a
  start-up group, an arm) and never to its rank; at most seven hues in any figure, so the
  fourteen start-up components (analysis.STARTUP_COMPONENTS) are folded into the seven RQ3 groups;
- one y-axis per panel, and small multiples instead of crowded panels;
- thin marks: 2 px lines, 8 px markers with a 2 px surface ring, a 2 px surface gap between
  stacked segments, solid hairline grids; text in text inks, never in a series colour;
- identity never by colour alone: a legend everywhere, plus direct labels (ECDF) or marker
  shapes (regime shares). tables.md is each figure's table view.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from s2zbench import constants, labeller
from s2zbench.analysis import TOTAL_COMPONENT

# Light-mode surface and inks of the reference palette.
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Categorical slots 1-7 in their validated order. Adjacent pairs pass the CVD and normal-vision
# gates; slots 1-3 also pass all-pairs, which the regime figure's overlapping markers need.
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
MARKERS = ("o", "s", "D", "^", "v", "P", "X")

LINE_PT = 1.5  # 2 px
MARKER_PT = 6.0  # 8 px
RING_PT = 1.5  # 2 px surface ring around markers, and the gap between stacked segments
HAIRLINE_PT = 0.75  # 1 px

GPU_ORDER = ("A40", "L40S")
# The arms that measure start regimes: the confirmatory arms only (ARCHITECTURE v0.5). E1 is the
# pilot and reaches numbers.json only in its pilot section; E0 never does.
REGIME_ARMS = tuple(constants.CONFIRMATORY_ARMS)
# One small multiple per label; the hue and marker shape of a point name its arm (slots 1-3).
# KEPT_ALIVE (PROTOCOL v0.3) adds no hue beyond the validated palette: it takes a panel of its
# own and reuses each arm's slot and marker shape, drawn hollow (HOLLOW_LABELS), so the arm keeps
# its identity while the panel reads as a platform finding (the worker never scaled down), not
# a kind of start.
REGIME_LABELS = (
    labeller.RESUMED,
    labeller.KEPT_ALIVE,
    labeller.PRE_STARTED,
    labeller.COLD_PULL,
    labeller.COLD_CACHED,
    labeller.UNHEALTHY_RESTART,
    labeller.WARM,
)
HOLLOW_LABELS = frozenset({labeller.KEPT_ALIVE})
# RQ3's groups, in the order a start happens: one hue each, seven in all. Every name in
# analysis.STARTUP_COMPONENTS sits in exactly one group. The handler's own bookkeeping (the
# refusal check, the /proc identity reads, the residency scan and the GPU identity, which may
# run nvidia-smi) answers no RQ3 question, so it joins "Other benchmark steps" rather than
# taking a hue of its own. Unknown phases join the last group too.
STARTUP_GROUPS = (
    ("Platform start", ("platform_start_s",)),
    ("Python and imports", ("interpreter_s", "handler_setup_s", "import_runpod_s", "import_torch_s")),
    ("CUDA init", ("cuda_init_s",)),
    ("Model load", ("model_load_s",)),
    ("Classifier load", ("classifier_load_s",)),
    ("First-inference overhead", ("first_inference_overhead_s",)),
    ("Other benchmark steps", ("safety_check_s", "process_identity_s", "residency_scan_s", "gpu_identity_s", "ready_to_pickup_s")),
)

_RC = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, so output does not depend on the host
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.labelsize": 8.5,
    "axes.labelcolor": INK_2,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "svg.fonttype": "path",
    "svg.hashsalt": "s2zbench",
    "pdf.fonttype": 42,
}
_METADATA = {"svg": {"Date": None}, "pdf": {"CreationDate": None, "ModDate": None}}

# Direct-label offsets in points from the anchor: (dx, dy, ha, va).
_UPPER_LEFT = (-5.0, 4.0, "right", "bottom")
_LOWER_RIGHT = (5.0, -4.0, "left", "top")
_UPPER_RIGHT = (5.0, 4.0, "left", "bottom")
_LOWER_LEFT = (-5.0, -4.0, "right", "top")


@dataclass(frozen=True)
class _Kit:
    """The matplotlib classes render() imported, handed to the drawing functions."""

    Figure: Any
    Canvas: Any
    Line2D: Any
    Patch: Any


def render(numbers: Mapping[str, Any], out_dir: str | Path) -> list[str]:
    """Write warm_ecdf, startup_phases and regime_shares as SVG and PDF; return the paths.

    `numbers` is what analysis.summarize returned, or numbers.json loaded back. A figure whose
    data is absent is skipped rather than drawn empty.
    """
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")  # never switch backends under an interactive session
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    kit = _Kit(Figure, FigureCanvasAgg, Line2D, Patch)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with matplotlib.rc_context(_RC):
        for stem, draw in (("warm_ecdf", _warm_ecdf), ("startup_phases", _startup_phases), ("regime_shares", _regime_shares)):
            fig = draw(numbers, kit)
            if fig is not None:
                written.extend(_save(fig, out / stem))
    return written


# --- the three figures ----------------------------------------------------------------------


def _warm_ecdf(numbers: Mapping[str, Any], kit: _Kit) -> Any:
    """Small multiples, one per model: an ECDF step line per GPU, the median marked and labelled."""
    rows = [r for r in numbers.get("warm") or [] if r.get("ecdf") and r.get("median_s") is not None]
    if not rows:
        return None
    models = sorted({r["model"] for r in rows})
    gpus = _ordered({r["gpu"] for r in rows}, GPU_ORDER)[: len(SLOTS)]
    style = {gpu: (SLOTS[i], MARKERS[i]) for i, gpu in enumerate(gpus)}
    ncols = 1 if len(models) == 1 else 2
    nrows = math.ceil(len(models) / ncols)
    fig, axes = _grid(kit, nrows, ncols, panel_w=2.9, panel_h=2.0, top=1.0, sharey=True)
    renderer = fig.canvas.get_renderer()
    for index, ax in enumerate(axes.flat):
        if index >= len(models):
            ax.set_visible(False)
            continue
        series = sorted((r for r in rows if r["model"] == models[index] and r["gpu"] in style), key=lambda r: gpus.index(r["gpu"]))
        xmax = max(point[0] for r in series for point in r["ecdf"])
        ax.set_xlim(0.0, xmax * 1.1 if xmax > 0 else 1.0)
        ax.set_ylim(0.0, 1.02)
        _share_axis(ax)
        _style_axes(ax, grid_axis="y")
        ax.set_title(models[index])
        for r in series:
            colour, marker = style[r["gpu"]]
            xs = [point[0] for point in r["ecdf"]]
            ps = [point[1] for point in r["ecdf"]]
            ax.step([xs[0], *xs], [0.0, *ps], where="post", color=colour, linewidth=LINE_PT, zorder=2)
            ax.plot([r["median_s"]], [0.5], linestyle="none", marker=marker, markersize=MARKER_PT, color=colour,
                    markeredgecolor=SURFACE, markeredgewidth=RING_PT, zorder=3)
        _label_medians(ax, renderer, series)
        if index + ncols >= len(models):
            ax.set_xlabel("warm handler time (s)")
        if index % ncols == 0:
            ax.set_ylabel("share of warm jobs")
    handles = [_line_key(kit, colour, marker) for colour, marker in style.values()]
    _header(fig, "Warm handler time",
            "ECDF per model and GPU, warm jobs only; the dot and its label give the median (n and IQR in tables.md)",
            handles, list(style), ncol=len(style))
    return fig


def _label_medians(ax: Any, renderer: Any, series: Sequence[Mapping[str, Any]]) -> None:
    """Label each median where no curve can be: up-left of the left-most, down-right of the others.

    Above 0.5 and left of the smallest median every ECDF is still below 0.5; below 0.5 and right
    of the largest median every ECDF is already above it. Other spots are fallbacks.
    """
    placed: list[Any] = []
    by_median = sorted(series, key=lambda r: r["median_s"])
    # Short labels fit beside both medians; n and the IQR stay in tables.md.
    texts = {id(r): f"{r['gpu']} {_seconds(r['median_s'])}" for r in by_median}
    _room_right_of(ax, renderer, by_median[-1]["median_s"], texts[id(by_median[-1])], _LOWER_RIGHT[0])
    for rank, r in enumerate(by_median):
        if rank == 0 and len(by_median) > 1:
            candidates = (_UPPER_LEFT, _LOWER_RIGHT, _UPPER_RIGHT, _LOWER_LEFT)
        else:
            candidates = (_LOWER_RIGHT, _UPPER_RIGHT, _UPPER_LEFT, _LOWER_LEFT)
        _direct_label(ax, renderer, r["median_s"], 0.5, texts[id(r)], candidates, placed)


def _room_right_of(ax: Any, renderer: Any, x: float, text: str, offset_pt: float) -> None:
    """Widen the x-axis just enough for `text`, set offset_pt right of data x, to fit inside.

    The anchor sits at (x - x0) / (x1 - x0) of the axes width W; the label needs its own width
    plus the offset after it, so x1 >= x0 + (x - x0) * W / (W - label - offset).
    """
    probe = ax.annotate(text, (x, 0.5), xytext=(offset_pt, 0.0), textcoords="offset points", fontsize=8)
    label_px = probe.get_window_extent(renderer).width
    probe.remove()
    frame = ax.get_window_extent(renderer)
    free_px = frame.width - label_px - (offset_pt + 2.0) * ax.figure.dpi / 72.0
    x0, x1 = ax.get_xlim()
    if free_px > 0 and x > x0:
        needed = x0 + (x - x0) * frame.width / free_px
        if needed > x1:
            ax.set_xlim(x0, needed)


def _startup_phases(numbers: Mapping[str, Any], kit: _Kit) -> Any:
    """One horizontal stacked bar per model x GPU: the component medians, folded into RQ3 groups."""
    known = {name for _, names in STARTUP_GROUPS for name in names} | {TOTAL_COMPONENT}
    bars = []
    for group in numbers.get("startup") or []:
        medians = {c["name"]: c["median_s"] for c in group.get("components") or [] if c.get("median_s") is not None}
        # A negative median (an overhead below the warm median) draws nothing; tables.md keeps it.
        values = [math.fsum(max(0.0, medians[name]) for name in names if name in medians) for _, names in STARTUP_GROUPS]
        values[-1] += math.fsum(max(0.0, v) for name, v in medians.items() if name not in known)
        if math.fsum(values) > 0:
            bars.append((group["model"], group["gpu"], values))
    if not bars:
        return None
    bars.sort(key=lambda bar: (bar[0], _rank(bar[1], GPU_ORDER)))
    present = [i for i in range(len(STARTUP_GROUPS)) if any(bar[2][i] > 0 for bar in bars)]
    n = len(bars)
    fig, axes = _grid(kit, 1, 1, panel_w=4.6, panel_h=0.42 * n, left=1.45, right=0.7, top=1.0)
    ax = axes[0][0]
    ys = list(range(n - 1, -1, -1))  # the first bar on top
    lefts = [0.0] * n
    for i in range(len(STARTUP_GROUPS)):
        widths = [bar[2][i] for bar in bars]
        if i in present:
            ax.barh(ys, widths, left=lefts, height=0.56, color=SLOTS[i], edgecolor=SURFACE, linewidth=RING_PT, zorder=2)
        lefts = [left + width for left, width in zip(lefts, widths)]
    totals = [math.fsum(bar[2]) for bar in bars]
    for y, total in zip(ys, totals):
        ax.annotate(f"{total:.1f} s", (total, y), xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=INK_2)
    ax.set_xlim(0.0, max(totals) * 1.05)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{model} · {gpu}" for model, gpu, _ in bars], color=INK)
    _style_axes(ax, grid_axis="x")
    ax.set_xlabel("seconds (sum of per-component medians)")
    handles = [kit.Patch(facecolor=SLOTS[i], edgecolor="none") for i in present]
    _header(fig, "Start-up anatomy of a new process",
            "First job of each new process; a bar stacks component medians, so it is not a median total",
            handles, [STARTUP_GROUPS[i][0] for i in present], ncol=4, left_in=1.45)
    return fig


def _regime_shares(numbers: Mapping[str, Any], kit: _Kit) -> Any:
    """Small multiples, one per label: share of labelled starts against idle gap, per arm, with CIs."""
    every = list((numbers.get("regimes") or {}).get("pooled") or [])
    pooled = [r for r in every if r.get("arm") in REGIME_ARMS and r.get("n_labelled") and (r.get("gap_s") or 0) > 0]
    labels = [label for label in REGIME_LABELS if any(r["counts"].get(label) for r in pooled)]
    if not pooled or not labels:
        return None
    arms = [arm for arm in REGIME_ARMS if any(r["arm"] == arm for r in pooled)]
    omitted = sorted({str(r.get("arm")) for r in every} - set(REGIME_ARMS))
    gaps = sorted({r["gap_s"] for r in pooled})
    ncols = min(3, len(labels))
    nrows = math.ceil(len(labels) / ncols)
    fig, axes = _grid(kit, nrows, ncols, panel_w=2.0, panel_h=1.6, top=1.0, wgap=0.3, hgap=0.7, sharey=True)
    for index, ax in enumerate(axes.flat):
        if index >= len(labels):
            ax.set_visible(False)
            continue
        ax.set_xscale("log")
        ax.set_xlim(gaps[0] / 2.0, gaps[-1] * 2.0)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks(gaps)
        ax.set_xticklabels([_duration(g) for g in gaps])
        ax.minorticks_off()
        _share_axis(ax)
        _style_axes(ax, grid_axis="y")
        ax.set_title(labels[index])
        for i, arm in enumerate(arms):
            _draw_arm(ax, labels[index], [r for r in pooled if r["arm"] == arm], REGIME_ARMS.index(arm), i, len(arms))
        if index + ncols >= len(labels):
            ax.set_xlabel("idle gap before the start")
        if index % ncols == 0:
            ax.set_ylabel("share of labelled starts")
    handles, names = [], []
    for arm in arms:
        first = next(r for r in pooled if r["arm"] == arm)
        slot = REGIME_ARMS.index(arm)
        handles.append(_line_key(kit, SLOTS[slot], MARKERS[slot]))
        names.append(f"{arm}: FlashBoot {'on' if first.get('flashboot') == 'FLASHBOOT' else 'off'}, {first.get('gpu') or 'GPU n/a'}")
    subtitle = "Start jobs; Wilson 95% CIs; points nudged sideways where arms share a gap"
    if HOLLOW_LABELS & set(labels):
        subtitle += "; hollow: KEPT_ALIVE, the worker never scaled down"
    if omitted:
        subtitle += "; not shown: " + ", ".join(omitted)
    _header(fig, "Start regime by idle gap", subtitle, handles, names, ncol=len(handles))
    return fig


def _draw_arm(ax: Any, label: str, records: Sequence[Mapping[str, Any]], slot: int, position: int, n_arms: int) -> None:
    """One arm's share of `label` at each gap, nudged sideways (in log space) from the other arms.

    A HOLLOW_LABELS panel swaps the marker's fill and ring: the same slot and shape, no new hue.
    """
    records = sorted(records, key=lambda r: r["gap_s"])
    nudge = 1.15 ** (position - (n_arms - 1) / 2)
    cells = [r["shares"][label] for r in records]
    shares = [c["share"] for c in cells]
    below = [c["share"] - c["ci"][0] for c in cells]
    above = [c["ci"][1] - c["share"] for c in cells]
    hollow = label in HOLLOW_LABELS
    ax.errorbar([r["gap_s"] * nudge for r in records], shares, yerr=[below, above], color=SLOTS[slot], ecolor=SLOTS[slot],
                elinewidth=1.0, capsize=0, linestyle="-" if len(records) > 1 else "none", linewidth=LINE_PT,
                marker=MARKERS[slot], markersize=MARKER_PT, markerfacecolor=SURFACE if hollow else SLOTS[slot],
                markeredgecolor=SLOTS[slot] if hollow else SURFACE, markeredgewidth=RING_PT, zorder=3)


# --- shared helpers -------------------------------------------------------------------------


def _grid(kit: _Kit, nrows: int, ncols: int, *, panel_w: float, panel_h: float, left: float = 0.75, right: float = 0.3,
          top: float = 1.0, bottom: float = 0.55, wgap: float = 0.45, hgap: float = 0.6, sharey: bool = False) -> tuple[Any, Any]:
    """A figure sized from its panels plus fixed margins in inches.

    The layout is final before anything is measured, so direct labels can be fitted with the
    renderer; saving with a tight bounding box only trims the margins.
    """
    width = left + ncols * panel_w + (ncols - 1) * wgap + right
    height = top + nrows * panel_h + (nrows - 1) * hgap + bottom
    fig = kit.Figure(figsize=(width, height))
    kit.Canvas(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False, sharey=sharey)
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height, top=1 - top / height,
                        wspace=wgap / panel_w, hspace=hgap / panel_h)
    return fig, axes


def _header(fig: Any, title: str, subtitle: str, handles: list[Any], names: list[str], ncol: int, left_in: float = 0.75) -> None:
    """Title, subtitle and the legend, left-aligned with the plots, above them."""
    width, height = fig.get_size_inches()
    x = left_in / width
    fig.text(x, 1 - 0.1 / height, title, ha="left", va="top", fontsize=11, color=INK)
    fig.text(x, 1 - 0.33 / height, subtitle, ha="left", va="top", fontsize=8, color=INK_2)
    if handles:
        fig.legend(handles, names, loc="upper left", bbox_to_anchor=(x, 1 - 0.5 / height), ncol=max(1, ncol), frameon=False,
                   borderaxespad=0.0, borderpad=0.0, handlelength=1.8, columnspacing=1.4, fontsize=8, labelcolor=INK_2)


def _style_axes(ax: Any, grid_axis: str) -> None:
    """Recessive chrome: hairline axes, no tick marks, a solid hairline grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(HAIRLINE_PT)
    ax.tick_params(length=0, colors=INK_2)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=HAIRLINE_PT, linestyle="-")
    ax.set_axisbelow(True)


def _share_axis(ax: Any) -> None:
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0%", "50%", "100%"])


def _line_key(kit: _Kit, colour: str, marker: str) -> Any:
    return kit.Line2D([], [], color=colour, linewidth=LINE_PT, marker=marker, markersize=MARKER_PT,
                      markeredgecolor=SURFACE, markeredgewidth=RING_PT)


def _direct_label(ax: Any, renderer: Any, x: float, y: float, text: str, candidates: Iterable[tuple[float, float, str, str]],
                  placed: list[Any]) -> bool:
    """Put `text` beside (x, y) at the first offset whose box stays inside the axes and clear of
    labels already placed. When none fits, no label is drawn: the legend still names the series."""
    frame = ax.get_window_extent(renderer)
    for dx, dy, ha, va in candidates:
        label = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8,
                            color=INK_2, zorder=4)
        box = label.get_window_extent(renderer)
        inside = box.x0 >= frame.x0 and box.x1 <= frame.x1 and box.y0 >= frame.y0 and box.y1 <= frame.y1
        if inside and not any(box.overlaps(other) for other in placed):
            placed.append(box)
            return True
        label.remove()
    return False


def _seconds(value: float) -> str:
    """Three significant figures or so: '95.7 s', '2.30 s'."""
    return f"{value:.1f} s" if abs(value) >= 10 else f"{value:.2f} s"


def _duration(seconds: float) -> str:
    """60 -> '1 min', 600 -> '10 min', 3600 -> '1 h', 28800 -> '8 h'."""
    if seconds >= 3600 and seconds % 3600 == 0:
        return f"{seconds / 3600:g} h"
    if seconds >= 60 and seconds % 60 == 0:
        return f"{seconds / 60:g} min"
    return f"{seconds:g} s"


def _rank(value: str, preferred: Sequence[str]) -> tuple[int, str]:
    return (preferred.index(value) if value in preferred else len(preferred), value)


def _ordered(values: Iterable[str], preferred: Sequence[str]) -> list[str]:
    """Preferred names first, in their order, then the rest alphabetically: colour follows the name."""
    return sorted(set(values), key=lambda v: _rank(v, preferred))


def _save(fig: Any, stem: Path) -> list[str]:
    paths = []
    for ext, metadata in _METADATA.items():
        path = stem.with_name(f"{stem.name}.{ext}")
        fig.savefig(path, format=ext, metadata=metadata, bbox_inches="tight", pad_inches=0.08)
        paths.append(str(path))
    return paths
