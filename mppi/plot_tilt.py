"""Plot success on a tilted landing box against its tilt, or against friction.

Reads the evaluations of `mppi.sim_mppi --pad-roll r --friction mu mu` saved as
`<policy>_roll<r>_mu<mu>_s<seed>.npz` in one directory, `policy` being `nh` (no
history) or `rma`, and draws one panel per adapting planner with the four
combinations of the two levels, as `mppi.plot_change_distance` does.

  uv run python -m mppi.plot_tilt logs/mppi/tilt --against tilt --friction 0.3
  uv run python -m mppi.plot_tilt logs/mppi/tilt --against friction --tilt 15

`--measure feet_on` counts a run only if every foot also ended on the box.
Several directories are pooled; runs saved before that measure existed are left
out of it.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

from mppi.plot_change_distance import METHODS, PLANNERS, draw

FILE = re.compile(r"(nh|rma)_roll([0-9.]+)_mu([0-9.]+)_s(\d+)\.npz")


MEASURES = {
  "success": "Success, %",
  "feet_on": "Landed with every foot on the box, %",
}


def load(
  directories: list[Path], against: str, tilt: float, friction: float, measure: str
) -> dict[tuple[str, str, float], np.ndarray]:
  """`measure` of every run, pooled over seeds, by (policy, planner, swept
  value): the tilt at friction `friction`, or the friction at tilt `tilt`."""
  pooled: dict[tuple[str, str, float], list[np.ndarray]] = {}
  for path in sorted(f for d in directories for f in d.glob("*.npz")):
    match = FILE.fullmatch(path.name)
    if match is None:
      continue
    roll, mu = float(match[2]), float(match[3])
    if against == "tilt" and mu != friction:
      continue
    if against == "friction" and roll != tilt:
      continue
    data = np.load(path)
    for mode in ("nominal", *PLANNERS):
      if f"{mode}_{measure}" in data.files:
        cell = (match[1], mode, roll if against == "tilt" else mu)
        pooled.setdefault(cell, []).append(np.asarray(data[f"{mode}_{measure}"], float))
  return {cell: np.concatenate(runs) for cell, runs in pooled.items()}


def table(rates: dict[tuple[str, str, float], np.ndarray], planners: list[str]) -> None:
  """Print the percentage of every cell: a row per swept value, a block per
  planner, the four combinations of the two levels as columns."""
  values = sorted({v for _, _, v in rates})
  for planner in planners:
    print(f"[table] {PLANNERS[planner]}")
    print("  value  " + "  ".join(f"{label:>18}" for label, *_ in METHODS))
    for value in values:
      row = []
      for _, policy, adapts, *_ in METHODS:
        runs = rates.get((policy, planner if adapts else "nominal", value))
        row.append("-" if runs is None else f"{100 * runs.mean():.0f} (n={len(runs)})")
      print(f"  {value:5g}  " + "  ".join(f"{cell:>18}" for cell in row))


def main() -> None:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  p.add_argument("directories", type=Path, nargs="+", help="Pooled, if several.")
  p.add_argument("--against", choices=("tilt", "friction"), default="tilt")
  p.add_argument("--tilt", type=float, default=15.0, help="Fixed tilt, degrees.")
  p.add_argument("--friction", type=float, default=0.3, help="Fixed friction.")
  p.add_argument("--out", type=Path, default=None)
  p.add_argument("--planners", nargs="+", choices=PLANNERS, default=list(PLANNERS))
  p.add_argument("--measure", choices=MEASURES, default="success")
  args = p.parse_args()

  success = load(args.directories, args.against, args.tilt, args.friction, args.measure)
  table(success, args.planners)
  ylabel = MEASURES[args.measure]
  out = args.out or Path(f"logs/mppi/tilt_against_{args.against}.pdf")
  # A foot holds on a slope only if the friction is above the slope's tangent.
  if args.against == "tilt":
    label = f"Tilt of the landing box, degrees   (friction {args.friction:g})"
    limit = math.degrees(math.atan(args.friction))
    mark = (limit, "feet cannot hold")
    draw(success, args.planners, label, out, mark=mark, mark_top=True, ylabel=ylabel)
  else:
    label = f"Foot friction   (landing box tilted {args.tilt:g} degrees)"
    limit = math.tan(math.radians(args.tilt))
    draw(
      success,
      args.planners,
      label,
      out,
      descending=True,
      mark=(limit, "feet cannot hold"),
      mark_top=True,
      ticks=[v for v in (1.0, 0.7, 0.5, 0.4, 0.3) if any(v == k[2] for k in success)],
      ylabel=ylabel,
    )


if __name__ == "__main__":
  main()
