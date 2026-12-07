"""Plot success against the time the planner takes to compute a plan.

Reads the evaluations of `mppi.sim_mppi --plan-delay d --replan-every e` saved
as `<policy>_<condition>_delay<d>_every<e>_<foresee|plain>_s<seed>.npz` in one
directory, `policy` being `nh` (no history) or `rma`. In the default evaluation
the simulation waits for the planner; with a delay of d policy steps a plan
comes into force d steps after the state it was computed from, and the planner
re-plans no more often than that. Draws one panel per adapting planner with the
four combinations of the two levels, as `mppi.plot_change_distance` does, and
prints every table.

  uv run python -m mppi.plot_plan_delay logs/mppi/plan_delay --condition g7mu03
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from mppi.plot_change_distance import METHODS, PLANNERS, draw

FILE = re.compile(r"(nh|rma)_(\w+?)_delay(\d+)_every(\d+)_(foresee|plain)_s(\d+)\.npz")
MODES = ("nominal", *PLANNERS)
Runs = dict[tuple[str, str, float], np.ndarray]


def load(directory: Path, condition: str, dt: float) -> dict[str, Runs]:
  """Success of every run, pooled over seeds, by (policy, planner, seconds), in
  three sweeps: "delay" (plans come late, and the planner plans for that),
  "plain" (they come late and it does not), and "period" (no delay, the seconds
  being the time between re-plans)."""
  pooled: dict[str, dict[tuple[str, str, float], list[np.ndarray]]] = {
    "delay": {},
    "plain": {},
    "period": {},
  }
  for path in sorted(directory.glob("*.npz")):
    match = FILE.fullmatch(path.name)
    if match is None or match[2] != condition:
      continue
    delay, every, foresee = int(match[3]), int(match[4]), match[5] == "foresee"
    sweeps = []
    if every == 5 and foresee:
      sweeps.append(("delay", delay * dt))
    if every == 5 and (delay == 0 or not foresee):
      sweeps.append(("plain", delay * dt))
    if delay == 0:
      sweeps.append(("period", every * dt))
    data = np.load(path)
    for mode in MODES:
      if f"{mode}_success" not in data.files:
        continue
      runs = np.asarray(data[f"{mode}_success"], float)
      for sweep, seconds in sweeps:
        pooled[sweep].setdefault((match[1], mode, seconds), []).append(runs)
  return {
    sweep: {cell: np.concatenate(runs) for cell, runs in cells.items()}
    for sweep, cells in pooled.items()
  }


def table(title: str, rates: Runs) -> None:
  """Print the percentage of every cell: a row per time, a column per policy
  and planner."""
  columns = sorted({(policy, mode) for policy, mode, _ in rates})
  if not columns:
    return
  print(f"[table] {title}")
  print("  seconds  " + "  ".join(f"{p + ' ' + m:>14}" for p, m in columns))
  for seconds in sorted({v for _, _, v in rates}):
    row = []
    for policy, mode in columns:
      runs = rates.get((policy, mode, seconds))
      row.append("-" if runs is None else f"{100 * runs.mean():.0f} (n={len(runs)})")
    print(f"  {seconds:7.2f}  " + "  ".join(f"{cell:>14}" for cell in row))


def main() -> None:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  p.add_argument("directory", type=Path)
  p.add_argument("--condition", default="g7mu03", help="As in the file names.")
  p.add_argument("--out", type=Path, default=Path("logs/mppi/plan_delay.pdf"))
  p.add_argument(
    "--planners", nargs="+", choices=PLANNERS, default=["online", "residual"]
  )
  p.add_argument("--dt", type=float, default=0.02, help="Policy step, s.")
  args = p.parse_args()

  sweeps = load(args.directory, args.condition, args.dt)
  table("A plan comes into force this long after its state (foreseen)", sweeps["delay"])
  table("The same, the planner not planning for the delay", sweeps["plain"])
  table("No delay, this long between re-plans", sweeps["period"])
  delay = sweeps["delay"]
  planners = [
    planner
    for planner in args.planners
    if any(
      (policy, planner, v) in delay for _, policy, *_ in METHODS for *_, v in delay
    )
  ]
  if not planners:
    return
  draw(
    delay,
    planners,
    "Time the planner takes per plan, s",
    args.out,
    ticks=[0.0, 0.1, 0.2, 0.3, 0.5],
  )


if __name__ == "__main__":
  main()
