"""How well the planner's copies predict the jump of a robot whose physics changed.

Robots with their own gravity, foot friction, trunk mass and centre of mass run
and jump under fixed random plans. Every few steps of the run-up each robot's
state is copied into a simulated copy that is rolled out over the planner's
horizon under the same plan, once per kind of copy:

- `nominal`: gravity 9.81, friction 1.0,
- `online`: gravity and friction as estimated explicitly so far,
- `residual`: nominal physics plus the learned residual, with the coefficients
  fitted on the run-up so far,
- `oracle`: the true gravity and friction (and the pull, if there is one).

The predicted paths and landings are compared with what the robot then does.

  uv run python -m mppi.check_jump_prediction --checkpoint <model.pt> \
    --trunk-mass 0.8 1.35
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mjlab.tasks.box_jump.mdp import JumpCommand, JumpPhase
from mjlab.tasks.box_jump.mdp import physics_change as PhysicsChange
from mppi.jump_planner import NOMINAL_GRAVITY
from mppi.learn_jump_residual import JumpResidualFeatures
from mppi.run_box_jump import course_of, load_policy, make_env
from mppi.sim_mppi import PhysicsEstimators, ResidualFitter, pull_trunk

TASK_ID = "Mjlab-BoxJump-Unitree-Go1-Agile"
KINDS = ("nominal", "online", "residual", "residual-trunk", "oracle")
LEADS = ((0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.6))
"""Bins of how long before its take-off a prediction was made, s."""


def predict(copies, steps: int) -> dict[str, torch.Tensor]:
  """Roll the loaded copies out under the plan they were loaded with."""
  obs = copies.vec.get_observations()
  path, landed_at = [], torch.full((copies.n,), -1, device=copies.dev)
  cmd: JumpCommand = copies.cmd
  for h in range(steps):
    obs = copies.step(obs)
    path.append(cmd.position().clone())
    new = (cmd.phase == JumpPhase.LANDED) & (landed_at < 0)
    landed_at[new] = h
  pos = cmd.position()
  return {
    "path": torch.stack(path, dim=1),  # (N, H, 3).
    "landed": landed_at >= 0,
    "landing_x": (cmd.landing_x - cmd.course()[0]).clone(),
    "success": cmd.success & (pos[:, 2] > -0.1),
  }


def run(args: argparse.Namespace) -> dict[str, torch.Tensor]:
  env = make_env(args)
  vec, policy = load_policy(env, args)
  n, dev, dt = env.num_envs, env.device, env.step_dt
  cmd = env.command_manager.get_term("jump")
  assert isinstance(cmd, JumpCommand)
  change = env.event_manager.get_term_cfg("physics_change").func
  assert isinstance(change, PhysicsChange)
  features = JumpResidualFeatures.load(args.features, dev)
  fitter = ResidualFitter(args, env, policy, features)
  copies, residual = fitter.twin, fitter.residual
  estimators = PhysicsEstimators(env)
  edge = course_of(args).layout(0.0).edge
  horizon, steps = round(args.horizon / dt), round(args.duration / dt)

  gen = torch.Generator(device=dev).manual_seed(args.seed)

  def uniform(lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=dev)

  vec.reset()
  obs = vec.get_observations()
  pull_trunk(env, args.pull)
  nan = torch.full((n,), torch.nan, device=dev)
  # One plan per robot, held; sideways and turning steer to the centre line.
  cmd.set_plan(
    uniform(1.5, 3.2), edge - uniform(0.15, 0.9), uniform(0.6, 2.5), vy=nan, wz=nan
  )
  nominal_g = torch.full((n,), NOMINAL_GRAVITY, device=dev)
  nominal_mu = torch.ones(n, device=dev)
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  out: dict[str, list[torch.Tensor]] = {}

  def put(name: str, value: torch.Tensor) -> None:
    out.setdefault(name, []).append(value.detach().clone().cpu())

  for step in range(steps):
    g_est, mu_est = estimators.update()
    running = cmd.phase == JumpPhase.RUN
    if step % args.every == 0 and step + horizon <= steps and bool(running.any()):
      physics = {
        "online": (g_est, mu_est),
        "oracle": (change.gravity.clone(), change.friction.clone()),
      }
      for kind in args.kinds:
        copies.residual = residual if kind.startswith("residual") else None
        residual.joints = kind != "residual-trunk"
        pull_trunk(copies.env, args.pull if kind == "oracle" else None)
        copies.load(env, *physics.get(kind, (nominal_g, nominal_mu)))
        for key, value in predict(copies, horizon).items():
          put(f"{kind}/{key}", value)
      copies.residual, residual.joints = None, True
      pull_trunk(copies.env, None)
      put("made_at", torch.full((n,), step))
      put("made_running", running)
      put("made_g", g_est)
      put("made_mu", mu_est)
      put("made_coef", residual.coef)
    with torch.no_grad():
      action = policy(obs)
    fitter.begin(action)
    obs, *_ = vec.step(action)
    fitter.end(running & ~fell)
    pos = cmd.position()
    fell |= (pos[:, 2] < -0.1) | (
      env.scene["robot"].data.projected_gravity_b[:, 2] > -0.5
    )
    put("pos", pos)
    put("phase", cmd.phase)
    put("success", cmd.success & (pos[:, 2] > -0.1))
    put("landing_x", cmd.landing_x - cmd.course()[0])
  data = {k: torch.stack(v) for k, v in out.items()}
  data["gravity"], data["friction"] = change.gravity.cpu(), change.friction.cpu()
  data["dt"], data["horizon"] = torch.tensor(dt), torch.tensor(horizon)
  env.close()
  fitter.close()
  return data


def report(data: dict[str, torch.Tensor], kinds: list[str]) -> None:
  """Errors of each kind of copy, by how long before take-off it predicted."""
  dt, horizon = float(data["dt"]), int(data["horizon"])
  phase, pos = data["phase"], data["pos"]  # (T, N), (T, N, 3).
  n = phase.shape[1]
  robots = torch.arange(n)
  left = (phase != JumpPhase.RUN).float()
  takeoff = torch.where(left.any(0), left.argmax(0), phase.shape[0])  # (N,).
  made_at, running = data["made_at"], data["made_running"]  # (M, N).
  lead = (takeoff[None] - made_at) * dt
  end = made_at + horizon - 1  # The step the horizon's last position is of.
  real_end = pos[end, robots[None]]  # (M, N, 3).
  real_landed = phase[end, robots[None]] == JumpPhase.LANDED
  real_ok = data["success"][end, robots[None]]
  real_x = data["landing_x"][end, robots[None]]
  # The path the robot took over each prediction's horizon, (M, N, H, 3).
  idx = made_at[..., None] + torch.arange(horizon)
  real_path = pos[idx, robots[None, :, None]]
  print(
    "[check] error of the predicted landing point along the course, of the"
    " position at the\n[check] end of the horizon and of the path (m);"
    " outcome = on the box or not at the end"
  )
  header = (
    f"{'lead (s)':>9} {'kind':15s} {'n':>5} {'landing x':>20} {'end pos':>8}"
    f" {'path':>6} {'outcome':>8} {'said ok, was not':>17}"
  )
  for lo, hi in LEADS:
    use = running & (lead > lo) & (lead <= hi)
    print("[check] " + header)
    for kind in kinds:
      both = use & real_landed & data[f"{kind}/landed"]
      dx = (data[f"{kind}/landing_x"] - real_x)[both]
      d_end = (data[f"{kind}/path"][:, :, -1] - real_end).norm(dim=-1)[use]
      d_path = (data[f"{kind}/path"] - real_path).norm(dim=-1).mean(-1)[use]
      said = data[f"{kind}/success"]
      agree = (said == real_ok)[use].float().mean().item()
      wrong_ok = (said & ~real_ok)[use].float().sum().item()
      not_ok = (~real_ok)[use].float().sum().item()
      print(
        f"[check] {lo:3.1f}-{hi:3.1f}   {kind:15s} {int(use.sum()):5d}"
        f" {dx.abs().median().item():6.3f} med {dx.square().mean().sqrt().item():6.3f}"
        f" rms {d_end.median().item():8.3f} {d_path.median().item():6.3f}"
        f" {agree:8.1%} {int(wrong_ok):7d} of {int(not_ok):5d}"
      )


def main() -> None:
  p = argparse.ArgumentParser(description="Check the copies' predictions of the jump.")
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--task", default=TASK_ID)
  p.add_argument(
    "--features", type=Path, default=Path("logs/mppi/jump_residual_features.pt")
  )
  p.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
  p.add_argument("--num-envs", type=int, default=512)
  p.add_argument("--duration", type=float, default=6.0)
  p.add_argument("--horizon", type=float, default=2.0)
  p.add_argument("--every", type=int, default=10, help="Steps between predictions.")
  p.add_argument("--gravity", type=float, nargs=2, default=(7.0, 12.0))
  p.add_argument("--friction", type=float, nargs=2, default=(0.3, 1.2))
  p.add_argument(
    "--trunk-mass", type=float, nargs=2, default=None, help="Range of scales."
  )
  p.add_argument(
    "--nominal-com",
    action="store_true",
    help="Drop the task's random shift of the trunk's centre of mass.",
  )
  p.add_argument(
    "--pull",
    type=float,
    nargs=3,
    default=None,
    help="A constant force on the trunk, N, world axes: a kind of change the"
    " features were not trained on. The oracle's copies have it too.",
  )
  p.add_argument("--gap", type=float, default=0.5)
  p.add_argument("--pad-offset", type=float, default=0.0)
  p.add_argument("--pad-roll", type=float, default=0.0, help="Tilt, degrees.")
  p.add_argument("--save", type=Path, default=None)
  p.add_argument("--load", type=Path, default=None, help="Report a saved run.")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  args.constant_physics = True
  args.change_before = 1.0
  args.change_prob = 0.0
  args.video = False
  torch.manual_seed(args.seed)
  data = torch.load(args.load) if args.load else run(args)
  if args.save:
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.save)
  report(data, args.kinds)


if __name__ == "__main__":
  main()
