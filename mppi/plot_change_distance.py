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

  success = load(args.directory, "success")
  distances = sorted({d for _, _, d in success})
  runs = max(len(v) for v in success.values())
  fig, axes = plt.subplots(
    1,
    len(args.planners),
    figsize=(2.4 * len(args.planners), 2.75),
    sharey=True,
    squeeze=False,
    facecolor=SURFACE,
  )
  for ax, planner in zip(axes[0], args.planners, strict=True):
    style(ax)
    for label, policy, adapts, color, marker, dashes in METHODS:
      mode = planner if adapts else "nominal"
      xs = [d for d in distances if (policy, mode, d) in success]
      rate = np.array([success[policy, mode, d].mean() for d in xs])
      n = np.array([len(success[policy, mode, d]) for d in xs])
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
    if args.committed is not None:
      ax.axvline(args.committed, color=AXIS, lw=1.0, zorder=1)
      ax.text(
        args.committed + 0.06,
        3,
        "jump committed",
        fontsize=7,
        color=MUTED,
        rotation=90,
        ha="right",
        va="bottom",
      )
    ax.set_title(PLANNERS[planner], fontsize=8.5, color=INK, loc="left")
    ax.set_xlim(max(distances) + 0.08, min(distances) - 0.08)  # Later to the right.
    ax.set_ylim(0, 102)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xticks([d for d in distances if d == round(d)] or distances)
  axes[0, 0].set_ylabel("Success, %", fontsize=8.5, color=INK_2)
  axes[0, len(args.planners) // 2].set_xlabel(
    "Distance before the edge at which gravity and friction change, m"
    "   (right: later, less time to adapt)",
    fontsize=8.5,
    color=INK_2,
  )
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=len(METHODS),
    frameon=False,
    fontsize=8.5,
    labelcolor=INK,
    handlelength=2.6,
    columnspacing=1.6,
  )
  fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.2)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.out, dpi=200)
  print(f"[plot] {runs} runs per point at most, shaded: one standard error")
  print(f"[saved] {args.out}")


if __name__ == "__main__":
  main()
