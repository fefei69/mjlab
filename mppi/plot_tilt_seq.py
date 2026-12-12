"""Tabulate and plot the jumps in a row over tilted boxes.

Reads the evaluations of `mppi.sim_mppi --next-pad ...` saved as
`<condition>_<policy>_s<seed>.npz` in the given directories, `policy` being `nh`
(no history) or `rma`, and pools them over seeds and directories. A run counts
if the robot landed on every box. Prints every cell, and draws one bar per
combination of the two levels (neither adapts, the policy only, the planner
only, both) for each condition, and with `--sweep` the same four against a
swept value, as lines. `--narrow` lays the figure out for one column of a
two-column page.

  uv run python -m mppi.plot_tilt_seq logs/mppi/tilt_seq logs/mppi/tilt_seq/main \\
    --conditions nominal g7 g12 side10 --out logs/mppi/tilt_seq.pdf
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

from mppi.plot_change_distance import (  # noqa: E402
  INK,
  INK_2,
  METHODS,
  PLANNERS,
  SURFACE,
  style,
)

FILE = re.compile(r"(\w+)_(nh|rma)_s(\d+)\.npz")
MODES = ("nominal", *PLANNERS)
NAMES = {
  "nominal": "Nominal",
  "g7": "Gravity 7",
  "g12": "Gravity 12",
  "side5": "5 N\nsideways",
  "side10": "10 N\nsideways",
  "side15": "15 N\nsideways",
  "g7side10": "Gravity 7\n+ 10 N",
  "g12side10": "Gravity 12\n+ 10 N",
}
# The same on two lines, for groups that stand close together.
NARROW_NAMES = {
  **NAMES,
  "g7": "Gravity\n7",
  "g12": "Gravity\n12",
  "side5": "5 N\npull",
  "side10": "10 N\npull",
  "side15": "15 N\npull",
}
Runs = dict[tuple[str, str, str], np.ndarray]


def load(directories: list[Path]) -> Runs:
  """Whether each run landed on every box, by (condition, policy, planner)."""
  pooled: dict[tuple[str, str, str], list[np.ndarray]] = {}
  for directory in directories:
    for path in sorted(directory.glob("*.npz")):
      match = FILE.fullmatch(path.name)
      if match is None:
        continue
      data = np.load(path)
      for mode in MODES:
        if f"{mode}_success" in data.files:
          cell = (match[1], match[2], mode)
          pooled.setdefault(cell, []).append(np.asarray(data[f"{mode}_success"], float))
  return {cell: np.concatenate(runs) for cell, runs in pooled.items()}


def rate(runs: np.ndarray) -> tuple[float, float]:
  """Percentage and its standard error."""
  p = float(runs.mean())
  return 100 * p, 100 * float(np.sqrt(p * (1 - p) / len(runs)))


def table(runs: Runs, conditions: list[str]) -> None:
  print("[table] landed on every box, % ± one standard error (runs)")
  for condition in conditions:
    for policy in ("nh", "rma"):
      cells = []
      for mode in MODES:
        cell = runs.get((condition, policy, mode))
        if cell is None:
          cells.append(f"{mode} -")
        else:
          p, se = rate(cell)
          cells.append(f"{mode} {p:3.0f} ± {se:1.0f} ({len(cell)})")
      print(f"  {condition:10s} {policy:3s}  " + "   ".join(cells))


def bars(
  ax: Axes,
  runs: Runs,
  conditions: list[str],
  planner: str,
  names: dict[str, str] = NAMES,
  text: float = 1.0,
) -> None:
  """Four bars per condition: the combinations of the two levels. `text`
  scales the labels' size."""
  width = 0.19
  for i, (label, policy, adapts, color, _, _) in enumerate(METHODS):
    mode = planner if adapts else "nominal"
    for j, condition in enumerate(conditions):
      cell = runs.get((condition, policy, mode))
      if cell is None:
        continue
      p, se = rate(cell)
      x = j + (i - 1.5) * (width + 0.02)
      ax.bar(x, p, width, color=color, label=label if j == 0 else None, zorder=3)
      ax.errorbar(x, p, yerr=se, color=INK_2, lw=0.7, capsize=1.5, zorder=4)
      if label == "Both":
        ax.text(
          x,
          p + se + 2,
          f"{p:.0f}",
          ha="center",
          va="bottom",
          fontsize=7 * text,
          color=INK,
        )
  ax.set_xticks(range(len(conditions)))
  ax.set_xticklabels(
    [names.get(c, c) for c in conditions],
    fontsize=7.5 * text if names is NAMES else 6.8 * text,
    color=INK_2,
  )
  ax.set_xlim(-0.55, len(conditions) - 0.45)
  ax.grid(axis="x", visible=False)


def lines(
  ax: Axes,
  runs: Runs,
  sweep: list[tuple[float, str]],
  planner: str,
  marks: float = 1.0,
) -> None:
  """The four combinations against a swept value, as in `plot_change_distance`.
  `marks` scales the lines and their markers."""
  for label, policy, adapts, color, marker, dashes in METHODS:
    mode = planner if adapts else "nominal"
    points = [(x, runs[c, policy, mode]) for x, c in sweep if (c, policy, mode) in runs]
    if not points:
      continue
    xs = [x for x, _ in points]
    p = np.array([rate(cell)[0] for _, cell in points])
    se = np.array([rate(cell)[1] for _, cell in points])
    ax.fill_between(xs, p - se, p + se, color=color, alpha=0.12, lw=0)
    ax.plot(
      xs,
      p,
      color=color,
      lw=1.6 * marks,
      ls=dashes,
      marker=marker,
      ms=5.5 * marks,
      mec=SURFACE,
      mew=0.9 * marks,
      label=label,
      clip_on=False,
      zorder=3,
    )
  ax.set_xticks([x for x, _ in sweep])


def main() -> None:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  p.add_argument("directories", type=Path, nargs="+")
  p.add_argument(
    "--conditions",
    nargs="+",
    default=["nominal", "g7", "g12", "side10"],
    help="The bars' groups, as in the file names, in this order.",
  )
  p.add_argument(
    "--sweep",
    nargs="+",
    default=None,
    metavar="VALUE:CONDITION",
    help="A second panel of lines: conditions against a value, e.g."
    " 0:nominal 5:side5 10:side10.",
  )
  p.add_argument("--sweep-label", default="Sideways pull on the trunk, N")
  p.add_argument("--planner", choices=PLANNERS, default="residual")
  p.add_argument(
    "--size",
    type=float,
    nargs=2,
    default=None,
    help="Width and height, inches; smaller makes the text larger in print.",
  )
  p.add_argument(
    "--narrow",
    action="store_true",
    help="For one column of a two-column page: 3.5 in wide unless --size says"
    " otherwise, the conditions' names on two lines, smaller text.",
  )
  p.add_argument("--out", type=Path, default=Path("logs/mppi/tilt_seq.pdf"))
  args = p.parse_args()

  runs = load(args.directories)
  everything = sorted({c for c, _, _ in runs})
  table(runs, [*args.conditions, *(c for c in everything if c not in args.conditions)])
  sweep = [(float(v), c) for v, c in (s.split(":") for s in args.sweep or [])]
  panels = 2 if sweep else 1
  wide = 3.5 + 2.3 * (panels - 1) + 0.45 * max(len(args.conditions) - 4, 0)
  text = 0.87 if args.narrow else 1.0
  fig, axes = plt.subplots(
    1,
    panels,
    figsize=args.size or ((3.5, 1.75) if args.narrow else (wide, 2.7)),
    sharey=True,
    squeeze=False,
    facecolor=SURFACE,
    width_ratios=[max(len(args.conditions), 3), 2.0 if args.narrow else 2.6][:panels],
  )
  for ax in axes[0]:
    style(ax)
    ax.tick_params(labelsize=8 * text)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
  names = NARROW_NAMES if args.narrow else NAMES
  bars(axes[0, 0], runs, args.conditions, args.planner, names, text)
  axes[0, 0].set_ylabel("Landed on every box, %", fontsize=8 * text, color=INK_2)
  if sweep:
    lines(axes[0, 1], runs, sweep, args.planner, marks=0.8 if args.narrow else 1.0)
    axes[0, 1].set_xlabel(args.sweep_label, fontsize=8 * text, color=INK_2)
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=4 if panels == 2 else 2,
    fontsize=7.5 * text,
    frameon=False,
    labelcolor=INK_2,
    handlelength=1.0 if args.narrow else 1.2,
    handletextpad=0.5 if args.narrow else 0.8,
    columnspacing=0.9 if args.narrow else 1.2,
  )
  rows = 1 if panels == 2 else 2
  if args.narrow:
    fig.tight_layout(rect=(0, 0, 1, 0.98 - 0.10 * rows), w_pad=0.6, pad=0.4)
  else:
    fig.tight_layout(rect=(0, 0, 1, 0.98 - 0.07 * rows), w_pad=1.0)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.out)
  fig.savefig(args.out.with_suffix(".png"), dpi=220)
  n = max(len(cell) for cell in runs.values())
  print(f"[plot] up to {n} runs per bar, error bars: one standard error")
  print(f"[saved] {args.out} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
  main()
