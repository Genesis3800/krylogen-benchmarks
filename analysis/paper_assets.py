"""Draw Figures 1, 3, 4 and 5 of the paper and write the rows of its Table 2.

Reads results/ only. Figure 2 is drawn in the paper's LaTeX source.
Run:  uv run --project harness python analysis/paper_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from study import GPUS, GROUPS, MODELS, ROOT, SHORT_NAMES

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, MUTED, GREY, PALE, DARK = "#191919", "#5a5a5a", "#9c9c9c", "#dedede", "#3a3f47"
GRID, BAND = "#e4e4e4", "#eef1f5"
COLUMN, PAGE = 3.33, 7.0  # widths in inches, as printed
SMALL = 8.5
INSTALLED = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in INSTALLED), "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 9,
    "pdf.fonttype": 42,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": MUTED,
    "xtick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.color": INK,
    "ytick.major.width": 0,
    "ytick.major.size": 0,
})


def save(fig, path: Path) -> None:
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def timeline(exploratory: dict, path: Path) -> None:
    """Figure 1: one fresh and one resumed start, to scale."""
    fresh, resumed = exploratory["figure_1"]["fresh"], exploratory["figure_1"]["resumed"]
    fig, ax = plt.subplots(figsize=(PAGE, 2.3))
    height, upper, lower, idle = 0.42, 1.45, 0.0, 5.0

    def draw(y: float, parts: list[tuple]) -> dict:
        """Draw (name, seconds, colour, label, label colour) end to end; return (start, end)."""
        x, where = 0.0, {}
        for name, seconds, colour, label, ink in parts:
            edge = dict(fc="white", ec=GREY, lw=0.7) if name == "queue" else dict(fc=colour, ec="none")
            ax.add_patch(Rectangle((x + 0.06, y), seconds - 0.12, height, **edge))
            if label:
                ax.text(x + seconds / 2, y + height / 2, f"{label}\n{seconds:.0f} s", color=ink,
                        ha="center", va="center", fontsize=SMALL, linespacing=1.05)
            where[name] = (x, x + seconds)
            x += seconds
        return where

    def bracket(start: float, end: float, y: float) -> None:
        ax.plot([start, start, end, end], [y - 0.09, y, y, y - 0.09], color=INK, lw=1.1,
                solid_capstyle="butt")
        ax.text((start + end) / 2, y + 0.07, f"Billed (calculated): about {end - start:.0f} s", ha="center",
                va="bottom", fontsize=9, fontweight="bold")

    def note(text: str, part: tuple, x: float, colour: str, shrink: float = 2) -> None:
        ax.annotate(text, (sum(part) / 2, upper), (x, upper - 0.33), fontsize=SMALL, color=colour,
                    ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=colour, lw=0.6, shrinkA=shrink, shrinkB=1))

    top = draw(upper, [
        ("queue", fresh["queue"], PALE, None, None),
        ("launch", fresh["launch"], ORANGE, "Launch", INK),
        ("libraries", fresh["libraries"], GREEN, "Libraries", INK),
        ("model", fresh["model"], BLUE, "Model loads", "white"),
        ("filter", fresh["filter_and_pickup"], GREY, None, None),
        ("image", fresh["image"], DARK, "Image is made", "white"),
        ("idle", idle, PALE, "Idle", INK),
    ])
    bracket(top["launch"][0], top["idle"][1], upper + height + 0.17)
    note("Queue, 1 s, not billed", top["queue"], 0, MUTED, shrink=0)
    note("Launch delay: the program cannot see it.", top["launch"], 9.2, INK)
    note("Safety filter loads, pick-up, 2 s", top["filter"], 31.2, MUTED)

    bottom = draw(lower, [
        ("queue", resumed["queue"], PALE, None, None),
        ("wake", resumed["wake"], ORANGE, None, None),
        ("image", resumed["image"], DARK, "Image is made", "white"),
        ("idle", idle, PALE, "Idle", INK),
    ])
    end = bottom["idle"][1]
    bracket(bottom["wake"][0], end, lower + height + 0.17)
    ax.text(end + 0.8, lower + height / 2, fontsize=SMALL, va="center",
            s="The worker wakes in under 1 s (orange) and need not load the model.")

    for y, label in ((upper, "Fresh\nstart"), (lower, "Resumed\nstart")):
        ax.text(-0.7, y + height / 2, label, ha="right", va="center", fontsize=9.5,
                fontweight="bold", linespacing=1.05)
    ax.set(xlim=(-0.1, 45.6), ylim=(-0.12, 2.42), yticks=[], xticks=range(0, 46, 5))
    ax.set_xlabel("Seconds after the request", labelpad=2)
    fig.subplots_adjust(left=0.112, right=0.995, top=0.995, bottom=0.175)
    save(fig, path)


def flashboot(numbers: dict, exploratory: dict, path: Path) -> None:
    """Figure 3: share of starts that resumed on the A40, by idle time."""
    shares = {(row["arm"], int(row["gap_s"]) // 60): row["shares"]["RESUMED"]
              for row in numbers["regimes"]["pooled"]}
    waits = exploratory["waits"]["median_by_group_and_idle_time_s"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    below = ax.get_xaxis_transform()
    places = [0, 1, 2, 3.45]
    conditions = [("E3", 1), ("E3", 10), ("E3", 60), ("E2", 1)]
    for x, (group, minutes) in zip(places, conditions):
        share = shares[(group, minutes)]
        low, high = (100 * limit for limit in share["ci"])
        ax.bar(x, 100 * share["share"], width=0.3, color=BLUE, zorder=2)
        ax.plot([x, x], [low, high], color=INK, lw=1, zorder=3)
        for limit in (low, high):
            ax.plot([x - 0.05, x + 0.05], [limit, limit], color=INK, lw=1, zorder=3)
        ax.text(x, high + 3, f"{share['k']} of {share['n']}", ha="center", va="bottom",
                fontweight="bold")
        ax.text(x, -0.165, f"{waits[f'{group} {minutes} min']:.0f} s", transform=below,
                ha="center", va="top", fontweight="bold")
    for y, label in ((-0.06, "Idle"), (-0.165, "Wait")):
        ax.text(-0.62, y, label, transform=below, ha="right", va="top", color=MUTED)
    for x, label in ((1, "FlashBoot on"), (3.45, "FlashBoot off")):
        ax.text(x, -0.285, label, transform=below, ha="center", va="top", fontweight="bold")
    ax.axvline(2.72, color=GRID, lw=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_xticks(places, [f"{minutes} min" for _, minutes in conditions])
    ax.tick_params(axis="x", length=0, colors=INK, pad=7)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.set(xlim=(-0.5, 4.2), ylim=(0, 112))
    ax.set_ylabel("Starts that resumed", labelpad=2)
    fig.subplots_adjust(left=0.165, right=0.995, top=0.985, bottom=0.29)
    save(fig, path)


def start_up_parts(numbers: dict) -> dict:
    """Median seconds of the four parts of a fresh start, by model and GPU type."""
    libraries = ("interpreter_s", "handler_setup_s", "safety_check_s", "process_identity_s",
                 "residency_scan_s", "import_runpod_s", "import_torch_s", "cuda_init_s",
                 "gpu_identity_s")
    parts = {}
    for row in numbers["startup"]:
        medians = {component["name"]: component["median_s"] for component in row["components"]}
        parts[(row["model"], row["gpu"])] = {
            "Queue and launch": medians["platform_start_s"],
            "Basic libraries": sum(medians[name] for name in libraries),
            "Model load": medians["model_load_s"],
            "Filter load, pick-up": medians["classifier_load_s"] + medians["ready_to_pickup_s"],
        }
    return parts


def anatomy(numbers: dict, path: Path) -> None:
    """Figure 4: where a fresh start spends its time."""
    parts = start_up_parts(numbers)
    colours = dict(zip(parts[(MODELS[0], GPUS[0])], (ORANGE, GREEN, BLUE, GREY)))
    fig, ax = plt.subplots(figsize=(COLUMN, 2.85))
    y, ticks = 0.0, []
    for model in MODELS:
        ax.text(0, y - 0.72, SHORT_NAMES[model], fontweight="bold", va="center")
        for gpu in GPUS:
            x = 0.0
            for name, seconds in parts[(model, gpu)].items():
                ax.barh(y, seconds - 0.18, left=x + 0.09, height=0.62, color=colours[name], zorder=2)
                x += seconds
            ax.text(x + 0.5, y, f"{x:.0f} s", va="center")
            ticks.append((y, gpu))
            y += 0.95
        y += 1.02
    ax.set_yticks([tick for tick, _ in ticks], [gpu for _, gpu in ticks])
    ax.set(xlim=(0, 41.5), ylim=(y - 1.4, -1.2), xticks=range(0, 41, 10))
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_xlabel("Seconds (sum of the medians of each part)", labelpad=2)
    handles = [Rectangle((0, 0), 1, 1, fc=colour) for colour in colours.values()]
    fig.legend(handles, list(colours), ncol=2, loc="upper center", bbox_to_anchor=(0.53, 1.005),
               frameon=False, borderaxespad=0, handlelength=0.9, handleheight=0.8,
               handletextpad=0.4, columnspacing=1.0, labelspacing=0.25)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.885, bottom=0.135)
    save(fig, path)


def bills(exploratory: dict, path: Path) -> None:
    """Figure 5: how far each bill was from the two predictions, in per cent of the bill."""
    registered = exploratory["registered_formulas"]["registered formula"]["miss_pct"]
    rule = exploratory["billing_rule"]["endpoints"]
    run_ids = {tuple(run_id.split("-")[:2]): run_id for run_id in rule}
    fig, ax = plt.subplots(figsize=(COLUMN, 3.05))
    ax.axvline(0, color=GREY, lw=0.7, zorder=1)
    diamond = dict(marker="D", ms=5.2, mfc=ORANGE, mec="white", mew=0.8, ls="")
    circle = dict(marker="o", ms=5.8, mfc=BLUE, mec="white", mew=0.8, ls="")
    y, ticks = 0.0, []
    for group, title in GROUPS.items():
        ax.text(-0.212, y - 1.02, title, fontweight="bold", va="center",
                transform=ax.get_yaxis_transform())
        for model in MODELS:
            run_id = run_ids[(group, model)]
            allowed = 100 * rule[run_id]["allowed_s"] / rule[run_id]["billed_s"]
            ax.add_patch(Rectangle((-allowed, y - 0.42), 2 * allowed, 0.84, fc=PALE, ec="none", zorder=0))
            miss = registered[run_id]
            # the two marks sit slightly above and below the line, so that both stay visible
            ax.plot(miss, y - 0.2, **diamond, zorder=3)
            ax.plot(rule[run_id]["miss_pct"], y + 0.2, **circle, zorder=4)
            if abs(miss) > allowed:
                ax.text(miss + (0.28 if miss > 0 else -0.28), y - 0.1, va="center",
                        ha="left" if miss > 0 else "right",
                        s=f"{miss:+.1f}%".replace("-", "\N{MINUS SIGN}"))
            ticks.append((y, SHORT_NAMES[model]))
            y += 1
        y += 1.1
    ax.text(0, -1.02, "allowed error", color=MUTED, ha="center", va="center",
            bbox=dict(fc=PALE, ec="none", pad=1.2))
    ax.set_yticks([tick for tick, _ in ticks], [name for _, name in ticks])
    ax.set(xlim=(-6.3, 7.0), ylim=(y - 1.5, -1.65))
    ax.set_xticks(range(-4, 7, 2), [f"{x}%".replace("-", "\N{MINUS SIGN}") for x in range(-4, 7, 2)])
    ax.set_xlabel("Bill minus prediction, in per cent of the bill", labelpad=2)
    fig.legend([plt.Line2D([], [], **diamond), plt.Line2D([], [], **circle)],
               ["Registered formula", "Exploratory rule"], ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.005), frameon=False, borderaxespad=0, handletextpad=0.1,
               columnspacing=0.9)
    fig.subplots_adjust(left=0.175, right=0.995, top=0.935, bottom=0.12)
    save(fig, path)


def table_2(exploratory: dict) -> str:
    """The LaTeX rows of Table 2: US cents per image, the cheaper GPU type in bold.

    There is no bold where the 95% interval of the difference includes zero.
    """
    table = exploratory["cost_per_image_usd"]
    compared = exploratory["l40s_against_a40_pct"]
    blocks = []
    for model in MODELS:
        lines = []
        for gpu, other in (GPUS, GPUS[::-1]):
            mine, theirs = table[f"{model} {gpu}"], table[f"{model} {other}"]
            cells = []
            for column in ("warm", "resumed_1", "fresh_1", "fresh_4"):
                if mine[column] is None:
                    cells.append("--")
                    continue
                cents = f"{100 * mine[column]:.2f}"
                low, high = compared[model].get(f"{column}_interval", (1, 1))
                clear = low > 0 or high < 0
                cheaper = clear and theirs[column] is not None and float(cents) < round(100 * theirs[column], 2)
                cells.append(rf"\textbf{{{cents}}}" if cheaper else cents)
            label = rf"\multirow{{2}}{{*}}{{{SHORT_NAMES[model]}}}" if gpu == GPUS[0] else ""
            lines.append(f"{label} & {gpu} & {mine['warm_time_s']:.1f} & {' & '.join(cells)} " + r"\\")
        blocks.append("\n".join(lines))
    return ("\n" + r"\addlinespace[2pt]" + "\n").join(blocks) + "\n"


def make(results: Path, paper: Path) -> None:
    numbers = json.loads((results / "numbers.json").read_text())
    exploratory = json.loads((results / "exploratory.json").read_text())
    figures = paper / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    timeline(exploratory, figures / "fig1-timeline.pdf")
    flashboot(numbers, exploratory, figures / "fig3-flashboot.pdf")
    anatomy(numbers, figures / "fig4-anatomy.pdf")
    bills(exploratory, figures / "fig5-bills.pdf")
    (paper / "table2-rows.tex").write_text(table_2(exploratory))


if __name__ == "__main__":
    make(ROOT / "results", ROOT / "paper")
    print("Wrote paper/figures/ and paper/table2-rows.tex")
