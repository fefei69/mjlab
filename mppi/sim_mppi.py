"""MPPI whose rollouts run in a simulator: the jump policy and the robot.

The planner keeps batched copies of the course, one per sampled plan. Every
re-plan it copies each robot's full state into its copies (joints, velocities,
the policy's last action, the command's state), sets the copies' gravity and
foot friction to its current belief, and runs the learned jump policy in every
copy under a different command sequence: forward speed, sideways speed and turn
rate at a few knots, plus when to take off and how hard. Each copy is scored
by where the robot ends up and whether it fell. No model of the policy is
fitted: the rollouts are the policy itself.

What the copies' physics is depends on the mode:

- `nominal`: gravity 9.81 and friction 1.0, no adaptation,
- `online`: gravity and friction estimated explicitly, from the feet's push and
  from foot slip (the kind of change is known),
- `residual`: nominal physics plus a learned residual whose coefficients are
  fitted online from how the robot's motion differs from the nominal
  simulator's (the kind of change is not known),
- `oracle`: the simulator's true gravity and friction.

The cost knows only geometry: the region the robot should come to rest in, and
falling (the trunk dropping below where it started, or tipping over).

  uv run python -m mppi.sim_mppi --checkpoint logs/rsl_rl/.../model_7999.pt
"""

from __future__ import annotations

import argparse
import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mediapy as media
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactSensor
from mjlab.tasks.box_jump.mdp import JumpCommand, JumpPhase
from mjlab.tasks.box_jump.mdp import physics_change as PhysicsChange
from mjlab.utils.buffers.circular_buffer import CircularBuffer
from mjlab.viewer.debug_visualizer import DebugVisualizer
from mppi.jump_planner import (
  NOMINAL_GRAVITY,
  CentroidalGravityEstimator,
  FrictionEstimator,
)
from mppi.jump_residual import OnlineResidual, StepStart, velocity
from mppi.learn_jump_residual import JumpResidualFeatures
from mppi.run_box_jump import (
  FEET,
  FEET_NORMALS,
  LINE_COLOR,
  course_of,
  load_policy,
  make_env,
)
from mppi.scene_export import SceneRecorder, foot_site_ids
from mppi.viz import PLAN_COLOR, TRAIL_COLOR, Hud, cost_colors, draw_polyline

TASK_ID = "Mjlab-BoxJump-Unitree-Go1-Robust"
MODES = ("nominal", "online", "residual", "oracle")
GOAL_COLOR = (0.30, 1.00, 0.85, 0.35)
MAX_SAMPLE_SEGMENTS = 6000  # Drawn segments of sampled paths per frame.


def observation_histories(env: ManagerBasedRlEnv) -> dict[str, CircularBuffer]:
  """The history buffer of every observation term that has one. Empty for a
  policy that sees only the current step."""
  groups = env.observation_manager._group_obs_term_history_buffer  # noqa: SLF001
  return {
    f"{group}/{term}": buffer
    for group, terms in groups.items()
    for term, buffer in terms.items()
  }


@dataclass(frozen=True)
class Lead:
  """What the robots do while a plan is being computed: they go on with the
  plan in force."""

  plan: torch.Tensor
  """The plan in force of every robot (N, D)."""
  since: float
  """Seconds into that plan now."""
  steps: int
  """Policy steps until the plan being computed comes into force."""


@dataclass(kw_only=True)
class SimMppiCfg:
  num_samples: int = 256
  """Sampled plans per robot per re-plan, one rollout each."""
  lam: float = 3.0
  """MPPI temperature, in cost units: weights are exp(-(S - S_min) / lam)."""
  horizon: float = 2.0
  """Seconds simulated ahead."""
  num_knots: int = 5
  """Knots of each planar command over the horizon, linearly interpolated."""
  sigma: tuple[float, float, float] = (0.3, 0.15, 0.2)
  """Noise on forward speed, sideways speed (m/s) and turn rate (rad/s)."""
  sigma_trigger: float = 0.2
  sigma_vz: float = 0.2
  low: tuple[float, float, float] = (0.0, -0.8, -1.0)
  high: tuple[float, float, float] = (4.0, 0.8, 1.0)
  vz_range: tuple[float, float] = (0.5, 2.5)
  start_vz: float = 1.2
  """Take-off speed of the plan a run-up starts with, m/s."""
  goal_margin: float = 0.15
  """The goal is the landing box shrunk by this much on every side, m."""
  w_goal: float = 4.0
  """Per metre from the goal, per second: get there as fast as possible."""
  w_terminal: float = 5.0
  """Per metre from the goal at the end of the horizon."""
  w_fall: float = 200.0
  """Per second after falling: far above any gain from speed."""
  w_feet: float = 0.0
  """Per second landed with a foot hanging off the landing box."""
  w_stop: float = 0.5
  """Per (m/s)^2 of speed at the end of the horizon, inside the goal."""
  physics_dt: float | None = None
  """Physics step of the planner's copies, s; None keeps the task's (0.005)."""
  w_smooth: float = 0.05
  """Per (m/s)^2 of change between neighbouring knots."""


class SimMppi:
  """Plans each robot's command sequence by rolling the policy out in copies."""

  def __init__(
    self,
    args: argparse.Namespace,
    num_robots: int,
    policy,
    cfg: SimMppiCfg | None = None,
  ) -> None:
    self.cfg = cfg = cfg or SimMppiCfg()
    self.n, self.k = num_robots, cfg.num_samples
    plan_args = argparse.Namespace(**vars(args))
    plan_args.num_envs = self.n * self.k
    plan_args.change_prob = 0.0
    plan_args.video = False
    plan_args.vz_range = cfg.vz_range
    plan_args.physics_dt = cfg.physics_dt
    # The copies are the robot as designed: no random shift of the trunk's
    # centre of mass, which each copy would draw differently from the robot.
    plan_args.nominal_com = True
    plan_args.trunk_mass = None
    self.env = make_env(plan_args)
    self.env.cfg.rewards = {}
    self.vec = RslRlVecEnvWrapper(self.env)
    self.policy = policy
    cmd = self.env.command_manager.get_term("jump")
    assert isinstance(cmd, JumpCommand)
    self.cmd = cmd
    change = self.env.event_manager.get_term_cfg("physics_change").func
    assert isinstance(change, PhysicsChange)
    self.physics = change
    self.robot = self.env.scene["robot"]
    self.feet = self.env.scene["feet_ground_contact"]
    self.histories = observation_histories(self.env)
    self.residual: OnlineResidual | None = None
    """If set, added to every copy's motion with the coefficients of its robot."""
    self.dev = self.env.device
    self.dt = self.env.step_dt
    self.steps = round(cfg.horizon / self.dt)
    self.knot_t = torch.linspace(0.0, cfg.horizon, cfg.num_knots, device=self.dev)
    self.src = torch.arange(self.n, device=self.dev).repeat_interleave(self.k)
    self.all = torch.arange(self.n * self.k, device=self.dev)
    nk = cfg.num_knots
    self.dim = 3 * nk + 2
    self.low = torch.tensor(
      [*[cfg.low[a] for a in range(3) for _ in range(nk)], 0.0, cfg.vz_range[0]],
      device=self.dev,
    )
    self.high = torch.tensor(
      [
        *[cfg.high[a] for a in range(3) for _ in range(nk)],
        cfg.horizon + 1.0,
        cfg.vz_range[1],
      ],
      device=self.dev,
    )
    self.sigma = torch.tensor(
      [
        *[cfg.sigma[a] for a in range(3) for _ in range(nk)],
        cfg.sigma_trigger,
        cfg.sigma_vz,
      ],
      device=self.dev,
    )
    self.mean = torch.zeros(self.n, self.dim, device=self.dev)
    self.restart()
    self.paths: torch.Tensor | None = None  # (N, K, H, 3) trunk positions.
    self.costs: torch.Tensor | None = None  # (N, K).
    # For recordings: the feet's paths of the last rollout, if asked for.
    self.foot_sites = foot_site_ids(self.env)
    self.keep_foot_paths = False
    self.foot_paths: torch.Tensor | None = None  # (N, K, H, 4, 3).

  def restart(self, robots: torch.Tensor | slice = slice(None)) -> None:
    """The plan to start a run-up with: a steady run, no jump yet."""
    nk = self.cfg.num_knots
    self.mean[robots] = 0.0
    self.mean[robots, :nk] = 1.5
    self.mean[robots, 3 * nk] = self.cfg.horizon + 0.5  # Not within the horizon.
    self.mean[robots, 3 * nk + 1] = self.cfg.start_vz

  @staticmethod
  def goal_of(cmd: JumpCommand, margin: float) -> tuple[torch.Tensor, ...]:
    """Where each of `cmd`'s robots should come to rest: where to land on its
    current jump's box, shrunk by `margin` on every side."""
    x0, x1, y0, y1 = cmd.landing_region()
    return x0 + margin, x1 - margin, y0 + margin, y1 - margin

  # Commands of a plan.

  def command_at(
    self, u: torch.Tensor, tau: float | torch.Tensor
  ) -> tuple[torch.Tensor, ...]:
    """Forward speed, sideways speed, turn rate, take-off now?, vz at time
    `tau` into plans `u` (..., D)."""
    nk = self.cfg.num_knots
    tau_t = torch.as_tensor(tau, device=self.dev, dtype=torch.float32)
    f = (tau_t / self.cfg.horizon * (nk - 1)).clamp(0.0, nk - 1)
    i0 = f.floor().long().clamp(max=nk - 2)
    w = f - i0
    out = []
    for a in range(3):
      knots = u[..., a * nk : (a + 1) * nk]
      lo = knots.gather(-1, i0.expand(knots.shape[:-1])[..., None])[..., 0]
      hi = knots.gather(-1, (i0 + 1).expand(knots.shape[:-1])[..., None])[..., 0]
      out.append(lo + w * (hi - lo))
    jump = tau_t >= u[..., 3 * nk]
    return out[0], out[1], out[2], jump, u[..., 3 * nk + 1]

  def shift(self, by: float) -> None:
    """Move the plans `by` seconds on: re-sample knots later, hold the last."""
    nk = self.cfg.num_knots
    t = (self.knot_t + by).clamp(max=self.cfg.horizon)
    f = t / self.cfg.horizon * (nk - 1)
    i0 = f.floor().long().clamp(max=nk - 2)
    w = f - i0
    for a in range(3):
      knots = self.mean[:, a * nk : (a + 1) * nk].clone()
      self.mean[:, a * nk : (a + 1) * nk] = knots[:, i0] + w * (
        knots[:, i0 + 1] - knots[:, i0]
      )
    self.mean[:, 3 * nk] -= by

  # Rollouts.

  def load(
    self, real: ManagerBasedRlEnv, gravity: torch.Tensor, friction: torch.Tensor
  ):
    """Copy every robot's state into its copies, with the believed physics.

    The state includes what the policy remembers: its observation history."""
    pd, rd = self.env.sim.data, real.sim.data
    for name in ("qpos", "qvel", "ctrl", "act", "qacc_warmstart"):
      dst, src = getattr(pd, name, None), getattr(rd, name, None)
      # Simulation data are Warp arrays behind a tensor-like proxy.
      if dst is not None and src is not None and dst.numel() > 0:
        dst[:] = src[self.src]
    real_robot = real.scene["robot"]
    self.robot.data.encoder_bias[:] = real_robot.data.encoder_bias[self.src]
    am, ram = self.env.action_manager, real.action_manager
    for name in ("_action", "_prev_action", "_prev_prev_action"):
      getattr(am, name)[:] = getattr(ram, name)[self.src]
    self.env.episode_length_buf[:] = real.episode_length_buf[self.src]
    real_cmd = real.command_manager.get_term("jump")
    assert isinstance(real_cmd, JumpCommand)
    self.cmd.copy_state(real_cmd, self.src, self.all)
    for name, theirs in observation_histories(real).items():
      ours = self.histories[name]
      # Oldest frame first, so the newest is the last slot.
      ours._buffer = theirs.buffer.transpose(0, 1)[:, self.src].contiguous()  # noqa: SLF001
      ours._pointer = ours.max_length - 1  # noqa: SLF001
      ours._num_pushes[:] = theirs._num_pushes[self.src]  # noqa: SLF001
    self.physics.gravity[:] = gravity[self.src]
    self.physics.friction[:] = friction[self.src]
    self.physics._write(self.all)  # noqa: SLF001
    self._refresh()

  def _refresh(self) -> None:
    """Derived quantities and observations of the state just written. Without
    this the policy's first action would come from the observation cached at
    the end of the last rollout.

    The newest frame of every observation history is of this same step, from
    before the state was written: it is replaced, not followed by another."""
    self.env.sim.forward()
    self.env.sim.sense()
    for buffer in self.histories.values():
      buffer._pointer = (buffer._pointer - 1) % buffer.max_length  # noqa: SLF001
      buffer._num_pushes.sub_(1).clamp_(min=0)  # noqa: SLF001
    self.env.observation_manager.compute(update_history=True)

  def step(self, obs) -> Any:
    """One policy step of every copy from observations `obs`; the next ones.

    With a residual, each copy's velocity is then corrected by the acceleration
    the residual predicts for that step times the step: the reverse of how the
    residual is measured (see `ResidualFitter`)."""
    with torch.no_grad():
      action = self.policy(obs)
      if self.residual is None:
        return self.vec.step(action)[0]
      start = StepStart.of(self.robot, action)
      self.vec.step(action)
      force = self.feet.data.force_history.mean(dim=2)
      coef = self.residual.coef[self.src]
      acc = self.residual.acceleration(start, force, coef)
      v = velocity(self.robot) + self.dt * acc
    self.robot.write_root_link_velocity_to_sim(v[:, :6])
    self.robot.write_joint_velocity_to_sim(v[:, 6:])
    self._refresh()
    return self.vec.get_observations()

  def rollout(
    self, u: torch.Tensor, lead: Lead | None = None
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Cost (N, K) and trunk paths (N, K, H, 3) of plans `u` (N, K, D). With
    `lead`, every copy first follows the plan in force for as long as it stays
    in force, and `u` starts after that; the rollout is no longer for it."""
    cfg, n, k = self.cfg, self.n, self.k
    flat = u.reshape(n * k, self.dim)
    held = 0 if lead is None else lead.steps
    in_force = None if lead is None else lead.plan[self.src]
    obs = self.vec.get_observations()
    x0, x1, y0, y1 = self.goal_of(self.cmd, cfg.goal_margin)
    fell = torch.zeros(n * k, dtype=torch.bool, device=self.dev)
    cost = torch.zeros(n * k, device=self.dev)
    paths, foot_paths = [], []
    inf = torch.full((n * k,), torch.inf, device=self.dev)
    dist = torch.zeros(n * k, device=self.dev)
    for h in range(self.steps):
      if lead is not None and in_force is not None and h < held:
        vx, vy, wz, jump, vz = self.command_at(in_force, lead.since + h * self.dt)
      else:
        vx, vy, wz, jump, vz = self.command_at(flat, (h - held) * self.dt)
      trigger = torch.where(jump, -inf, inf)
      self.cmd.set_plan(vx, trigger, vz, vy=vy, wz=wz)
      obs = self.step(obs)
      pos = self.cmd.position()
      fell |= (pos[:, 2] < -0.1) | (self.robot.data.projected_gravity_b[:, 2] > -0.5)
      dx = (x0 - pos[:, 0]).clamp(min=0) + (pos[:, 0] - x1).clamp(min=0)
      dy = (y0 - pos[:, 1]).clamp(min=0) + (pos[:, 1] - y1).clamp(min=0)
      dist = (dx.square() + dy.square()).sqrt()
      cost += self.dt * (cfg.w_goal * dist + cfg.w_fall * fell.float())
      if cfg.w_feet > 0.0:
        cost += self.dt * cfg.w_feet * self.cmd.foot_hanging().float()
      paths.append(pos.clone())
      if self.keep_foot_paths:
        feet = self.robot.data.site_pos_w[:, self.foot_sites]
        foot_paths.append(feet - self.env.scene.env_origins[:, None])
    speed = self.robot.data.root_link_lin_vel_w[:, :2].square().sum(-1)
    cost += cfg.w_terminal * dist + cfg.w_stop * (dist == 0).float() * speed
    nk = cfg.num_knots
    for a in range(3):
      knots = flat[:, a * nk : (a + 1) * nk]
      cost += cfg.w_smooth * knots.diff(dim=-1).square().sum(-1)
    cost = cost.reshape(n, k)
    paths = torch.stack(paths, 1).reshape(n, k, self.steps, 3)
    if self.keep_foot_paths:
      self.foot_paths = torch.stack(foot_paths, 1).reshape(n, k, self.steps, 4, 3)
    return cost, paths

  def plan(
    self,
    real: ManagerBasedRlEnv,
    gravity: torch.Tensor,
    friction: torch.Tensor,
    lead: Lead | None = None,
  ) -> None:
    """One MPPI update of every robot's plan, from its current state. With
    `lead`, the plans are for when they come into force (see `rollout`)."""
    cfg, n, k = self.cfg, self.n, self.k
    u = self.mean[:, None] + torch.randn(n, k, self.dim, device=self.dev) * self.sigma
    u = torch.minimum(torch.maximum(u, self.low), self.high)
    u[:, 0] = self.mean  # The current plan, unperturbed.
    self.load(real, gravity, friction)
    cost, paths = self.rollout(u, lead)
    cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6)
    weights = torch.softmax(-(cost - cost.min(1, keepdim=True).values) / cfg.lam, 1)
    self.mean = (weights[..., None] * u).sum(1)
    self.costs, self.paths = cost, paths

  def predict(
    self, real: ManagerBasedRlEnv, gravity: torch.Tensor, friction: torch.Tensor
  ) -> torch.Tensor:
    """Trunk paths (N, H, 3) of the current plans, rolled out from now. Sample 0
    of the last update is the plan from before it, not the one now followed."""
    self.load(real, gravity, friction)
    u = self.mean[:, None].expand(-1, self.k, -1).contiguous()
    return self.rollout(u)[1][:, 0]


def pull_trunk(env: ManagerBasedRlEnv, force: Sequence[float] | None) -> None:
  """Pull every robot's trunk with a constant force (N, world axes) from now
  on; None removes the pull. A reset removes it too."""
  robot = env.scene["robot"]
  ids = robot.find_bodies("trunk")[0]
  wrench = torch.zeros(env.num_envs, len(ids), 3, device=env.device)
  robot.write_external_wrench_to_sim(wrench, wrench, body_ids=ids)
  if force is not None:
    pull = wrench + torch.tensor(tuple(force), device=env.device)
    robot.write_external_wrench_to_sim(pull, wrench, body_ids=ids)


class ResidualFitter:
  """Measures the residual on the robots, one policy step at a time, and fits
  each robot's coefficients to it.

  A twin with nominal physics takes every robot's state and action before the
  step; after it, how much more the robot accelerated than its twin is the
  residual of that step.

    fitter.begin(action); vec.step(action); fitter.end(use)
  """

  def __init__(self, args, env: ManagerBasedRlEnv, policy, features, **kwargs) -> None:
    self.env, self.robot = env, env.scene["robot"]
    n, dev = env.num_envs, env.device
    self.twin = SimMppi(args, n, policy, SimMppiCfg(num_samples=1))
    self.residual = OnlineResidual(features, n, **kwargs)
    self._g = torch.full((n,), NOMINAL_GRAVITY, device=dev)
    self._mu = torch.ones(n, device=dev)
    self._start: StepStart | None = None

  def begin(self, action: torch.Tensor) -> None:
    """Before the robots step with `action`."""
    self.twin.load(self.env, self._g, self._mu)
    self._start = StepStart.of(self.robot, action)

  def end(self, use: torch.Tensor) -> torch.Tensor:
    """After the robots stepped: the residual (N, 18), world axes. The robots
    in `use` (N,) have it added to what their coefficients are fitted on."""
    assert self._start is not None
    self.twin.vec.step(self._start.action)
    acc = (velocity(self.robot) - velocity(self.twin.robot)) / self.env.step_dt
    force = self.twin.feet.data.force_history.mean(dim=2)
    self.residual.update(self._start, force, acc, use)
    return acc

  def close(self) -> None:
    self.twin.env.close()


class PhysicsEstimators:
  """Gravity from the feet's push and friction from foot slip, per robot: the
  explicit estimate, for a change whose kind is known."""

  def __init__(self, env: ManagerBasedRlEnv) -> None:
    self.robot = robot = env.scene["robot"]
    self.feet = env.scene["feet_ground_contact"]
    normals = env.scene[FEET_NORMALS]
    assert isinstance(normals, ContactSensor)
    self.normals = normals
    self.foot_sites = robot.find_sites(FEET, preserve_order=True)[0]
    self.masses = torch.as_tensor(
      env.sim.mj_model.body_mass[robot.indexing.body_ids.cpu()],
      dtype=torch.float32,
      device=env.device,
    )
    n, total = env.num_envs, float(self.masses.sum())
    self.gravity_est = CentroidalGravityEstimator(
      n, env.step_dt, total, device=env.device
    )
    self.friction_est = FrictionEstimator(n, device=env.device)

  def update(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Take in the last policy step; the gravity and friction estimates (N,)."""
    d = self.robot.data
    com_vel = (d.body_com_lin_vel_w * self.masses[None, :, None]).sum(1)
    self.gravity_est.update(self.feet.data.force_history, com_vel / self.masses.sum())
    contact, normal = self.normals.data.force, self.normals.data.normal
    assert contact is not None and normal is not None
    self.friction_est.update(contact, d.site_lin_vel_w[:, self.foot_sites], normal)
    return (
      self.gravity_est.gravity.clamp(3.0, 20.0),
      self.friction_est.friction.clamp(0.05, 2.0),
    )


# What the planner's copies run, as the videos name it.
MODE_LABELS = {
  "nominal": "nominal, fixed",
  "online": "explicit estimates",
  "residual": "nominal + learned residual",
  "oracle": "true",
}


def run_mode(
  mode, env, vec, policy, planner: SimMppi, args, fitter: ResidualFitter | None = None
) -> dict[str, np.ndarray]:
  torch.manual_seed(args.seed)
  vec.reset()
  obs = vec.get_observations()
  # A pull is a change of a kind no planner is told about; only the copies of
  # the true-value planner have it.
  pull_trunk(env, args.pull)
  pull_trunk(planner.env, args.pull if mode == "oracle" else None)
  n, dev, dt = env.num_envs, env.device, env.step_dt
  shown = args.video_robot  # The robot the video follows.
  robot = env.scene["robot"]
  cmd = env.command_manager.get_term("jump")
  assert isinstance(cmd, JumpCommand)
  change = env.event_manager.get_term_cfg("physics_change").func
  assert isinstance(change, PhysicsChange)
  estimators = PhysicsEstimators(env)
  planner.residual = None
  if mode == "residual":
    assert fitter is not None, "the residual mode needs --features"
    fitter.residual.reset()
    planner.residual = fitter.residual
  planner.restart()
  plan_t = 0.0
  # A planner that takes `delay` policy steps per plan: a plan comes into force
  # that long after the state it was computed from, and until then the robot
  # follows the one before. One plan is computed at a time.
  delay = args.plan_delay
  period = max(args.replan_every, delay)
  followed, followed_t = planner.mean.clone(), 0.0
  pending: tuple[int, torch.Tensor, float] | None = None
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  # The planner's gravity and friction at each robot's last re-plan before
  # take-off: what its jump was planned with.
  g_takeoff = torch.full((n,), torch.nan, device=dev)
  mu_takeoff = torch.full((n,), torch.nan, device=dev)
  layout = course_of(args).layout(0.0)
  origin = env.scene.env_origins[shown].cpu().numpy()
  onset = layout.edge - args.change_before
  trail: list[np.ndarray] = []
  view: dict[str, np.ndarray | None] = {"samples": None, "costs": None, "path": None}

  def shown_goal() -> list[float]:
    return [float(v[shown]) for v in planner.goal_of(cmd, planner.cfg.goal_margin)]

  def draw(vis: DebugVisualizer) -> None:
    if not args.constant_physics:
      line = origin + np.array([onset, 0.0, 0.005])
      half = np.array([0.03, layout.runup_half_width, 0.005])
      vis.add_box(line, half, np.eye(3), LINE_COLOR)
    x0, x1, y0, y1 = shown_goal()
    centre = origin + np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.004])
    size = np.array([(x1 - x0) / 2, (y1 - y0) / 2, 0.004])
    vis.add_box(centre, size, np.eye(3), GOAL_COLOR)
    samples, costs = view["samples"], view["costs"]
    if samples is not None and costs is not None:
      colors = cost_colors(costs)
      # When many are shown, coarser paths (the renderer holds 10,000 geoms) and
      # fainter ones, so that the plan being followed shows through.
      stride = -(-samples.shape[0] * samples.shape[1] // MAX_SAMPLE_SEGMENTS)
      fade = min(1.0, (24 / samples.shape[0]) ** 0.5)
      for i in np.argsort(costs)[::-1]:
        r, g, b, a = (float(c) for c in colors[i])
        path = np.concatenate([samples[i, ::stride], samples[i, -1:]])
        draw_polyline(vis, origin + path, 0.006 * fade**0.5, (r, g, b, a * fade))
    if view["path"] is not None:
      draw_polyline(vis, origin + view["path"], 0.022, PLAN_COLOR)
    if len(trail) > 1:
      draw_polyline(vis, np.array(trail), 0.01, TRAIL_COLOR)

  if args.video:
    env.manager_visualizers["jump_overlay"] = type(
      "Overlay", (), {"debug_vis": staticmethod(draw)}
    )()
  recorder = SceneRecorder(env, shown, dt) if args.export else None
  planner.keep_foot_paths = recorder is not None
  hud = Hud(
    "Box jump, MPPI with simulator rollouts",
    f"Planner's physics: {MODE_LABELS[mode]}",
    [
      ("Sampled rollouts (light = low cost)", "ramp"),
      ("Plan being followed", PLAN_COLOR),
      ("Path driven", TRAIL_COLOR),
    ]
    + ([] if args.constant_physics else [("Gravity and friction change", LINE_COLOR)]),
  )
  plan_ms: list[float] = []
  with contextlib.ExitStack() as stack:
    video = None
    if args.video:
      out = args.out.with_name(f"{args.out.stem}_{mode}{args.out.suffix}")
      out.parent.mkdir(parents=True, exist_ok=True)
      video = stack.enter_context(
        media.VideoWriter(out, shape=(720, 1280), fps=round(1.0 / dt))
      )
    for step in range(round(args.duration / dt)):
      t = step * dt
      g, mu = estimators.update()
      if mode in ("nominal", "residual"):
        g = torch.full((n,), NOMINAL_GRAVITY, device=dev)
        mu = torch.ones(n, device=dev)
      elif mode == "oracle":
        g, mu = change.gravity.clone(), change.friction.clone()

      running = cmd.phase == JumpPhase.RUN
      if pending is not None and step >= pending[0]:
        _, followed, followed_t = pending
        pending = None
      if step % period == 0 and bool(running.any()):
        # With the delay foreseen, the plan is for when it comes into force.
        lead = None
        if delay > 0 and args.foresee_delay:
          lead = Lead(followed, t - followed_t, delay)
        zero = t + (0.0 if lead is None else delay * dt)
        planner.shift(zero - plan_t)
        plan_t = zero
        start = time.perf_counter()
        planner.plan(env, g, mu, lead)
        if delay > 0:
          pending = (step + delay, planner.mean.clone(), plan_t)
        g_takeoff = torch.where(running, g, g_takeoff)
        mu_takeoff = torch.where(running, mu, mu_takeoff)
        torch.cuda.synchronize()
        plan_ms.append(1000 * (time.perf_counter() - start))
        if (
          (args.video or recorder is not None)
          and planner.paths is not None
          and planner.costs is not None
        ):
          pick = torch.randperm(planner.k)[: args.samples_shown]
          samples, costs = planner.paths[shown, pick], planner.costs[shown, pick]
          path = planner.predict(env, g, mu)[shown]
          view["samples"] = samples.cpu().numpy()
          view["costs"] = costs.cpu().numpy()
          view["path"] = path.cpu().numpy()
          if recorder is not None and bool(running[shown]):
            assert planner.foot_paths is not None
            recorder.plan(samples, costs, path, planner.foot_paths[shown, 0])
      if not bool(running[shown]):
        view["samples"] = view["costs"] = None
      plan, since = (planner.mean, plan_t) if delay == 0 else (followed, followed_t)
      vx, vy, wz, jump, vz = planner.command_at(plan, t - since)
      trigger = torch.where(jump, -torch.inf, torch.inf)
      cmd.set_plan(vx, trigger, vz, vy=vy, wz=wz)
      with torch.no_grad():
        action = policy(obs)
      if mode == "residual" and fitter is not None:
        # Fitted on the run-up only: all there is before the jump is chosen.
        fitter.begin(action)
        obs, *_ = vec.step(action)
        fitter.end(running & ~fell)
      else:
        obs, *_ = vec.step(action)
      fell |= cmd.position()[:, 2] < -0.1
      # Come to rest on a box that is not the last: on to the next jump.
      # With no pause the robot goes on without stopping first.
      rest_speed = 0.3 if args.pause > 0 else torch.inf
      ready = cmd.at_rest(after=args.pause, speed=rest_speed)
      onward = (ready & ~fell).nonzero().flatten()
      if len(onward) > 0:
        cmd.next_jump(onward)
        planner.restart(onward)
      trail.append(robot.data.root_link_pos_w[shown].cpu().numpy())
      if recorder is not None:
        recorder.frame(
          samples_on=view["samples"] is not None,
          time=t,
          phase=float(cmd.phase[shown]),
          speed=float(robot.data.root_link_lin_vel_b[shown, 0]),
          gravity=float(change.gravity[shown]),
          friction=float(change.friction[shown]),
          planner_gravity=float(g[shown]),
          planner_friction=float(mu[shown]),
        )
      if video is not None:
        readouts = [
          ("Time", f"{t:4.1f} s"),
          ("Phase", ("run", "takeoff", "flight", "landed")[int(cmd.phase[shown])]),
          ("Speed", f"{robot.data.root_link_lin_vel_b[shown, 0]:4.2f} m/s"),
          ("Command", f"vx {vx[shown]:.2f} vy {vy[shown]:+.2f} wz {wz[shown]:+.2f}"),
          ("Gravity", f"{change.gravity[shown]:5.2f} (planner {g[shown]:5.2f})"),
          ("Friction", f"{change.friction[shown]:4.2f} (planner {mu[shown]:4.2f})"),
        ]
        if args.pull is not None:
          pull = " ".join(f"{f:g}" for f in args.pull)
          readouts.append(("Pull", f"{pull} N" + (" (known)" * (mode == "oracle"))))
        video.add_image(hud.draw(env.render(), readouts))  # type: ignore[arg-type]
  last = cmd.stage == cmd.num_jumps - 1
  success = (cmd.success & last & ~fell).cpu().numpy()
  feet_on = success & cmd.feet_on_pad().cpu().numpy()
  # Boxes landed on and stayed on, of `cmd.num_jumps`.
  jumps = (cmd.stage + (cmd.success & ~fell).long()).cpu().numpy()
  if recorder is not None:
    recorder.save(
      args.export.with_name(f"{args.export.stem}_{mode}.npz"),
      mode=mode,
      success=bool(success[shown]),
      pull=np.array(args.pull if args.pull is not None else (0.0, 0.0, 0.0)),
      goal=np.array(shown_goal()) + origin[[0, 0, 1, 1]],
    )
    planner.keep_foot_paths = False
  print(
    f"[sim-mppi] {mode:8s} success {success.mean():6.1%}  fell"
    f" {fell.float().mean():6.1%}  planning {np.median(plan_ms):6.0f} ms per re-plan"
    f"  all feet on {feet_on.mean():6.1%}"
  )
  if cmd.num_jumps > 1:
    reached = "  ".join(
      f"{j}: {(jumps >= j).mean():.1%}" for j in range(1, cmd.num_jumps + 1)
    )
    print(f"[sim-mppi] {mode:8s} boxes landed on  {reached}")
  return {
    "success": success,
    "feet_on": feet_on,
    "jumps": jumps,
    "fell": fell.cpu().numpy(),
    "landed": (cmd.landing_x - cmd.course()[0]).cpu().numpy(),
    "final": cmd.position().cpu().numpy(),
    # Where the feet ended, relative to each spawn point, (N, 4, 3).
    "feet": (
      robot.data.site_pos_w[:, foot_site_ids(env)] - env.scene.env_origins[:, None]
    )
    .cpu()
    .numpy(),
    # The last jump's commanded forward and take-off speed, and the trunk's
    # velocity at lift-off.
    "takeoff_cmd": cmd.takeoff_cmd.cpu().numpy(),
    "takeoff_vel": cmd.takeoff_vel.cpu().numpy(),
    "g_takeoff": g_takeoff.cpu().numpy(),
    "mu_takeoff": mu_takeoff.cpu().numpy(),
  }


def main() -> None:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--task", default=TASK_ID)
  p.add_argument(
    "--modes", nargs="+", choices=MODES, default=["nominal", "online", "oracle"]
  )
  p.add_argument(
    "--features",
    type=Path,
    default=Path("logs/mppi/jump_residual_features.pt"),
    help="Learned features of the residual, for the residual mode.",
  )
  p.add_argument(
    "--residual-forgetting",
    type=float,
    default=1.0,
    help="Weight kept by the residual's measurements per step; below 1 it"
    " follows a change mid-run (0.96 remembers about 25 steps).",
  )
  p.add_argument(
    "--trunk-mass", type=float, nargs=2, default=None, help="Range of scales."
  )
  p.add_argument(
    "--pull",
    type=float,
    nargs=3,
    default=None,
    help="A constant force on the trunk, N, world axes (x along the course).",
  )
  p.add_argument("--num-envs", type=int, default=8)
  p.add_argument("--num-samples", type=int, default=256, help="Plans per robot.")
  p.add_argument("--lam", type=float, default=3.0, help="MPPI temperature.")
  p.add_argument(
    "--noise-scale", type=float, default=1.0, help="Scales every sampling noise."
  )
  p.add_argument(
    "--plan-physics-dt", type=float, default=None, help="Physics step of the copies."
  )
  p.add_argument("--horizon", type=float, default=2.0)
  p.add_argument(
    "--w-feet",
    type=float,
    default=SimMppiCfg.w_feet,
    help="Cost per second landed with a foot hanging off the landing box.",
  )
  p.add_argument(
    "--goal-margin",
    type=float,
    default=SimMppiCfg.goal_margin,
    help="The trunk's goal is the landing stretch shrunk by this much, m.",
  )
  p.add_argument(
    "--w-terminal",
    type=float,
    default=SimMppiCfg.w_terminal,
    help="Cost per metre from the goal at the end of the horizon.",
  )
  p.add_argument(
    "--start-vz",
    type=float,
    default=SimMppiCfg.start_vz,
    help="Take-off speed of the plan a run-up starts with, m/s.",
  )
  p.add_argument("--replan-every", type=int, default=5)
  p.add_argument(
    "--plan-delay",
    type=int,
    default=0,
    help="Policy steps a plan takes to compute: it comes into force that long"
    " after the state it was computed from, and re-planning is no more often"
    " than that. 0: the simulation waits for the planner.",
  )
  p.add_argument(
    "--foresee-delay",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="With --plan-delay, plan for the time the plan comes into force:"
    " rollouts first follow the plan in force for the delay.",
  )
  p.add_argument("--gravity", type=float, nargs=2, default=(7.0, 7.0))
  p.add_argument("--friction", type=float, nargs=2, default=(0.5, 0.5))
  p.add_argument(
    "--constant-physics",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Run at the given gravity and friction from the start; with"
    " --no-constant-physics they start nominal and change --change-before m"
    " before the edge.",
  )
  p.add_argument("--change-before", type=float, default=1.0)
  p.add_argument("--gap", type=float, default=None, help="Gap width, m (demo 0.5).")
  p.add_argument(
    "--pad-offset", type=float, default=None, help="Landing box sideways, m."
  )
  p.add_argument(
    "--pad-roll",
    type=float,
    default=0.0,
    help="Tilt of the landing box about the course's axis, degrees; positive"
    " slopes a box offset to +y down toward the centre line.",
  )
  p.add_argument("--pad-pitch", type=float, default=0.0, help="Tilt downhill, degrees.")
  p.add_argument("--pad-length", type=float, default=None, help="Landing box, m.")
  p.add_argument(
    "--next-pad",
    type=float,
    nargs=4,
    action="append",
    default=None,
    metavar=("GAP", "LENGTH", "OFFSET", "ROLL"),
    help="A further landing box, jumped onto from the one before; repeatable.",
  )
  p.add_argument(
    "--landing-length",
    type=float,
    default=None,
    help="How much of each landing box is for landing and stopping, m; the rest"
    " is the run-up to the next box.",
  )
  p.add_argument(
    "--pause",
    type=float,
    default=0.5,
    help="Seconds stopped on a landing box before the run-up to the next; 0"
    " starts it as soon as every foot is on the box, without stopping.",
  )
  p.add_argument("--change-prob", type=float, default=1.0)
  p.add_argument("--duration", type=float, default=5.0)
  p.add_argument("--video", action="store_true", help="Record one robot.")
  p.add_argument("--video-robot", type=int, default=0, help="Which robot to record.")
  p.add_argument("--samples-shown", type=int, default=256)
  p.add_argument("--out", type=Path, default=Path("logs/mppi/sim_mppi.mp4"))
  p.add_argument(
    "--export",
    type=Path,
    default=None,
    help="Record --video-robot's run for offline rendering (mppi/blender_scene.py).",
  )
  p.add_argument("--save", type=Path, default=None)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  if args.plan_delay > 0 and args.next_pad:
    p.error("--plan-delay is for a course with one landing box")

  cfg = SimMppiCfg(
    num_samples=args.num_samples,
    lam=args.lam,
    sigma=tuple(args.noise_scale * x for x in SimMppiCfg.sigma),
    sigma_trigger=args.noise_scale * SimMppiCfg.sigma_trigger,
    sigma_vz=args.noise_scale * SimMppiCfg.sigma_vz,
    horizon=args.horizon,
    goal_margin=args.goal_margin,
    w_terminal=args.w_terminal,
    start_vz=args.start_vz,
    w_feet=args.w_feet,
    physics_dt=args.plan_physics_dt,
  )
  args.vz_range = cfg.vz_range
  env = make_env(args)
  vec, policy = load_policy(env, args)
  planner = SimMppi(args, args.num_envs, policy, cfg)
  fitter = None
  if "residual" in args.modes:
    features = JumpResidualFeatures.load(args.features, args.device)
    fitter = ResidualFitter(
      args, env, policy, features, forgetting=args.residual_forgetting
    )
  results = {
    m: run_mode(m, env, vec, policy, planner, args, fitter) for m in args.modes
  }
  if args.save:
    flat: dict[str, Any] = {
      f"{m}_{k}": v for m, r in results.items() for k, v in r.items()
    }
    np.savez(args.save, **flat)
  env.close()
  planner.env.close()
  if fitter is not None:
    fitter.close()


if __name__ == "__main__":
  main()
