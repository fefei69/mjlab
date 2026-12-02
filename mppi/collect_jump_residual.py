"""Collect the box jump's residual dynamics, one policy step at a time.

Many robots run and jump, each under its own gravity, foot friction and trunk
mass, with random run-up speeds, take-off points and take-off speeds. At every
policy step each robot's state is copied into a twin that has nominal physics,
and both take the same action. The difference of their velocities after that
step, divided by the step, is the acceleration the nominal simulator does not
explain: the residual that features are later learned for (as in Neural-Fly)
and that the planner fits online.

  uv run python -m mppi.collect_jump_residual --checkpoint <model.pt> \
    --gravity 7 12 --friction 0.3 1.2 --out logs/mppi/jump_residual.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mjlab.tasks.box_jump.mdp import JumpCommand, JumpPhase
from mjlab.tasks.box_jump.mdp import physics_change as PhysicsChange
from mppi.jump_planner import NOMINAL_GRAVITY
from mppi.jump_residual import velocity
from mppi.run_box_jump import course_of, load_policy, make_env
from mppi.sim_mppi import SimMppi, SimMppiCfg

TASK_ID = "Mjlab-BoxJump-Unitree-Go1-Agile"


class RandomPlans:
  """Run-up speed, take-off point and take-off speed drawn once per robot, and
  sideways and turning commands that steer to the centre line with noise that is
  held for a random time."""

  def __init__(self, cmd: JumpCommand, edge: float, generator: torch.Generator):
    self.cmd, self.edge, self.gen = cmd, edge, generator
    n, dev = cmd.num_envs, cmd.device
    self.dev = dev
    self.run_speed = torch.zeros(n, device=dev)
    self.trigger_x = torch.zeros(n, device=dev)
    self.vz = torch.zeros(n, device=dev)
    self.noise = torch.zeros(n, 2, device=dev)
    self.timer = torch.zeros(n, device=dev)

  def _uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev)

  def reset(self) -> None:
    n = self.cmd.num_envs
    self.run_speed[:] = self._uniform(n, 1.5, 3.2)
    self.trigger_x[:] = self.edge - self._uniform(n, 0.15, 0.9)
    self.vz[:] = self._uniform(n, 0.6, 2.5)
    self.timer[:] = 0.0

  def apply(self, dt: float) -> None:
    cmd, cfg = self.cmd, self.cmd.cfg
    self.timer -= dt
    due = self.timer <= 0.0
    k = int(due.sum())
    if k:
      self.timer[due] = self._uniform(k, 0.5, 1.2)
      quiet = torch.rand(k, generator=self.gen, device=self.dev) < 0.4
      noise = torch.stack(
        [self._uniform(k, -0.4, 0.4), self._uniform(k, -0.5, 0.5)], dim=-1
      )
      self.noise[due] = torch.where(quiet[:, None], 0.0, noise)
    y = cmd.position()[:, 1]
    heading = cmd.robot.data.heading_w
    vy = (-cfg.steer_lateral * y + self.noise[:, 0]).clamp(-0.8, 0.8)
    wz = (-cfg.steer_yaw * heading + self.noise[:, 1]).clamp(-1.0, 1.0)
    cmd.set_plan(self.run_speed, self.trigger_x, self.vz, vy=vy, wz=wz)


def collect(args: argparse.Namespace) -> dict[str, torch.Tensor]:
  """Transitions (T, B, ...) with the residual acceleration of each step."""
  env = make_env(args)
  vec, policy = load_policy(env, args)
  n, dev, dt = env.num_envs, env.device, env.step_dt
  robot = env.scene["robot"]
  cmd = env.command_manager.get_term("jump")
  assert isinstance(cmd, JumpCommand)
  change = env.event_manager.get_term_cfg("physics_change").func
  assert isinstance(change, PhysicsChange)
  feet = env.scene["feet_ground_contact"]

  # The twin: one copy of every robot, nominal mass, gravity and friction.
  twin_args = argparse.Namespace(**vars(args))
  twin_args.gravity = (NOMINAL_GRAVITY, NOMINAL_GRAVITY)
  twin_args.friction = (1.0, 1.0)
  twin = SimMppi(twin_args, n, policy, SimMppiCfg(num_samples=1))
  twin_feet = twin.env.scene["feet_ground_contact"]
  nominal_g = torch.full((n,), NOMINAL_GRAVITY, device=dev)
  nominal_mu = torch.ones(n, device=dev)

  body_ids = robot.indexing.body_ids
  mass = env.sim.model.body_mass[:, body_ids].sum(-1)
  twin_mass = twin.env.sim.model.body_mass[:, twin.robot.indexing.body_ids].sum(-1)
  mass_scale = (mass / twin_mass.mean()).expand(n).clone()
  trunk = robot.indexing.body_ids[robot.find_bodies("trunk")[0]]
  com = env.sim.model.body_ipos[:, trunk].reshape(-1, 3)
  twin_com = twin.env.sim.model.body_ipos[:, trunk].reshape(-1, 3)
  com_offset = (com - twin_com[:1]).expand(n, 3).clone()

  gen = torch.Generator(device=dev).manual_seed(args.seed)
  plans = RandomPlans(cmd, course_of(args).layout(0.0).edge, gen)
  clip = getattr(vec, "clip_actions", None)
  steps = round(args.duration / dt)
  out: dict[str, list[torch.Tensor]] = {}

  def put(name: str, value: torch.Tensor) -> None:
    out.setdefault(name, []).append(value.detach().clone().cpu())

  for _ in range(args.rounds):
    vec.reset()
    obs = vec.get_observations()
    plans.reset()
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(steps):
      with torch.no_grad():
        action = policy(obs)
      if clip is not None:
        action = action.clamp(-clip, clip)
      twin.load(env, nominal_g, nominal_mu)
      d = robot.data
      before = velocity(robot)
      put("joint_pos", d.joint_pos - d.default_joint_pos)
      put("vel", before)
      put("quat", d.root_link_quat_w)
      put("gravity_b", d.projected_gravity_b)
      put("pos", cmd.position())
      put("action", action)
      put("command", cmd.command)
      put("phase", cmd.phase)
      # The robot's foot forces averaged over the last policy step, (B, feet,
      # 3), world: a measurement, not an input of the features.
      put("foot_force", feet.data.force_history.mean(dim=2))
      plans.apply(dt)
      obs, *_ = vec.step(action)
      twin.vec.step(action)
      after, twin_after = velocity(robot), velocity(twin.robot)
      pos = cmd.position()
      # The foot forces the nominal simulator computes during this step: what a
      # planner's copy has too.
      put("twin_foot_force", twin_feet.data.force_history.mean(dim=2))
      put("pos_gap", pos - twin.cmd.position())
      fell |= (pos[:, 2] < -0.1) | (robot.data.projected_gravity_b[:, 2] > -0.5)
      put("residual", (after - twin_after) / dt)
      put("nominal_acc", (twin_after - before) / dt)
      put("valid", ~fell)
      put("true_gravity", change.gravity)
      put("true_friction", change.friction)
      put("mass_scale", mass_scale)
      put("com_offset", com_offset)
  data = {k: torch.stack(v) for k, v in out.items()}
  data["steps_per_round"] = torch.tensor(steps)
  data["dt"] = torch.tensor(dt)
  env.close()
  twin.env.close()
  return data


def main() -> None:
  p = argparse.ArgumentParser(description="Collect the box jump's residual.")
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--task", default=TASK_ID)
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--rounds", type=int, default=1, help="Episodes per robot.")
  p.add_argument("--duration", type=float, default=5.0)
  p.add_argument("--gravity", type=float, nargs=2, default=(7.0, 12.0))
  p.add_argument("--friction", type=float, nargs=2, default=(0.3, 1.2))
  p.add_argument(
    "--trunk-mass", type=float, nargs=2, default=None, help="Range of scales."
  )
  p.add_argument(
    "--com-offset",
    action="store_true",
    help="Keep the task's random shift of the trunk's centre of mass.",
  )
  p.add_argument("--gap", type=float, default=0.5)
  p.add_argument("--pad-offset", type=float, default=0.0)
  p.add_argument("--out", type=Path, default=Path("logs/mppi/jump_residual.pt"))
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  args.constant_physics = True
  args.nominal_com = not args.com_offset
  args.change_before = 1.0
  args.change_prob = 0.0
  args.video = False
  torch.manual_seed(args.seed)
  data = collect(args)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  torch.save(data, args.out)
  valid = data["valid"].float().mean().item()
  jumped = (data["phase"] >= JumpPhase.FLIGHT).any(0).float().mean().item()
  print(
    f"[residual] {data['residual'].shape[0]} steps x {data['residual'].shape[1]}"
    f" robots, {valid:.1%} valid, {jumped:.1%} of robots jumped -> {args.out}"
  )


if __name__ == "__main__":
  main()
