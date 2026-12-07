"""Plot success against how far before the edge gravity and friction change.

Reads the evaluations of `mppi.sim_mppi --no-constant-physics --change-before d`
saved as `<policy>_d<d>_s<seed>.npz` in one directory, `policy` being `nh` (no
history) or `rma`, and draws one panel per adapting planner. Each panel has the
same four lines: neither level adapts, only the policy, only the planner, both.

  uv run python -m mppi.plot_change_distance logs/mppi/change_distance \\
    --out logs/mppi/change_distance.pdf
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

# The project's chart colours, as in plot_residual.py.
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PLANNERS = {
  "online": "Planner with explicit estimates",
  "residual": "Planner with learned residual",
  "oracle": "Planner told the true values",
}
# Label, policy, whether the planner adapts, colour, marker, line style.
METHODS = (
  ("Neither adapts", "nh", False, MUTED, "X", (0, (4, 2))),
  ("Policy only (RMA)", "rma", False, ORANGE, "s", "-"),
  ("Planner only", "nh", True, AQUA, "^", "-"),
  ("Both", "rma", True, BLUE, "o", "-"),
)
FILE = re.compile(r"(nh|rma)_d([0-9.]+)_s(\d+)\.npz")


def load(directory: Path, key: str) -> dict[tuple[str, str, float], np.ndarray]:
  """`key` of every run, pooled over seeds, by (policy, planner, distance)."""
  pooled: dict[tuple[str, str, float], list[np.ndarray]] = {}
  for path in sorted(directory.glob("*.npz")):
    match = FILE.fullmatch(path.name)
    if match is None:
      continue
    data = np.load(path)
    for mode in ("nominal", *PLANNERS):
      if f"{mode}_{key}" in data.files:
        cell = (match[1], mode, float(match[2]))
        pooled.setdefault(cell, []).append(np.asarray(data[f"{mode}_{key}"], float))
  return {cell: np.concatenate(runs) for cell, runs in pooled.items()}


def style(ax: Axes) -> None:
  ax.set_facecolor(SURFACE)
  ax.grid(True, color=GRID, lw=0.6)
  ax.set_axisbelow(True)
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(AXIS)
  ax.tick_params(colors=MUTED, length=0, labelsize=8)


def draw(
  success: dict[tuple[str, str, float], np.ndarray],
  planners: list[str],
  xlabel: str,
  out: Path,
  descending: bool = False,
  mark: tuple[float, str] | None = None,
  mark_top: bool = False,
  ticks: list[float] | None = None,
  ylabel: str = "Success, %",
) -> None:
  """One panel per planner of success against the swept value, the third entry
  of `success`'s keys (policy, planner, value). `descending` puts the largest
  value on the left; `mark` is a value to draw a labelled line at, the label at
  the bottom or (`mark_top`) the top; `ticks` default to the whole values;
  `ylabel` names what `success` holds."""
  values = sorted({v for _, _, v in success})
  ends = [*values, *([] if mark is None else [mark[0]])]
  runs = max(len(v) for v in success.values())
  # Fewer than three panels are too narrow for the legend in one row.
  legend_rows = 1 if len(planners) >= 3 else 2
  fig, axes = plt.subplots(
    1,
    len(planners),
    figsize=(max(2.4 * len(planners), 3.5), 2.5 + 0.25 * legend_rows),
    sharey=True,
    squeeze=False,
    facecolor=SURFACE,
  )
  for ax, planner in zip(axes[0], planners, strict=True):
    style(ax)
    for label, policy, adapts, color, marker, dashes in METHODS:
      mode = planner if adapts else "nominal"
      xs = [v for v in values if (policy, mode, v) in success]
      rate = np.array([success[policy, mode, v].mean() for v in xs])
      n = np.array([len(success[policy, mode, v]) for v in xs])
      error = np.sqrt(rate * (1 - rate) / n)
      ax.fill_between(
        xs, 100 * (rate - error), 100 * (rate + error), color=color, alpha=0.12, lw=0
      )
      ax.plot(
        xs,
        100 * rate,
        color=color,
        lw=1.6,
        ls=dashes,
        marker=marker,
        ms=5.5,
        mec=SURFACE,
        mew=0.9,
        label=label,
        clip_on=False,
        zorder=3,
      )
    pad = 0.03 * (max(ends) - min(ends))
    if mark is not None:
      ax.axvline(mark[0], color=AXIS, lw=1.0, zorder=1)
      ax.text(
        mark[0] + (0.67 if descending else -0.67) * pad,
        99 if mark_top else 3,
        mark[1],
        fontsize=7,
        color=MUTED,
        rotation=90,
        ha="right",
        va="top" if mark_top else "bottom",
      )
    ax.set_title(PLANNERS[planner], fontsize=8.5, color=INK, loc="left")
    low, high = min(ends) - pad, max(ends) + pad
    ax.set_xlim((high, low) if descending else (low, high))
    ax.set_ylim(0, 102)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xticks(ticks or [v for v in values if v == round(v)] or values)
  axes[0, 0].set_ylabel(ylabel, fontsize=8.5, color=INK_2)
  fig.supxlabel(xlabel, fontsize=8.5, color=INK_2)
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=len(METHODS) // legend_rows,
    frameon=False,
    fontsize=8.5,
    labelcolor=INK,
    handlelength=2.6,
    columnspacing=1.6,
  )
  fig.tight_layout(rect=(0, 0, 1, 0.98 - 0.07 * legend_rows), w_pad=1.2)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=200)
  print(f"[plot] {runs} runs per point at most, shaded: one standard error")
  print(f"[saved] {out}")


def main() -> None:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  p.add_argument("directory", type=Path)
  p.add_argument("--out", type=Path, default=Path("logs/mppi/change_distance.pdf"))
  p.add_argument("--planners", nargs="+", choices=PLANNERS, default=list(PLANNERS))
  p.add_argument(
    "--committed",
    type=float,
    default=None,
    help="Distance before the edge at which the planner stops re-planning, m:"
    " drawn as a line, if given.",
  )
  args = p.parse_args()
  draw(
    load(args.directory, "success"),
    args.planners,
    "Distance before the edge at which gravity and friction change, m"
    "   (right: later, less time to adapt)",
    args.out,
    descending=True,
    mark=None if args.committed is None else (args.committed, "jump committed"),
  )


if __name__ == "__main__":
  main()
