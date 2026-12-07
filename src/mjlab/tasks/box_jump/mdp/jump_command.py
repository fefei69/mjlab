"""The jump command: run, then take off with a commanded speed, then stop.

The command is ``(vx, vy, wz, vz)``: the planar velocity and turn rate to run
at, and a vertical speed. ``vz`` is 0 while running; above 0 it means take off
now with that vertical speed, and it stays set until touch-down. In training
a scripted coach plays the planner: it steers along the course, triggers the
jump just before the edge, and picks the take-off speed so that a ballistic
flight under the episode's true gravity lands on the box. After touch-down it
commands a stop. With ``coach=False`` a planner sets the run-up speed, the
trigger point and the take-off speed instead, through `set_plan`.

The term also tracks each episode's phase (run, take-off, flight, landed), the
velocity at lift-off, and whether the robot came to rest on the landing box.

On a course with further landing boxes, `next_jump` starts the run-up to the
next one from the box the robot has landed on.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.box_jump.course import BoxJumpCourseCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

__all__ = ["JumpCommand", "JumpCommandCfg", "JumpPhase"]

NOMINAL_GRAVITY = 9.81


class JumpPhase(IntEnum):
  RUN = 0
  TAKEOFF = 1
  """The jump is triggered; the feet have not all left the ground yet."""
  FLIGHT = 2
  LANDED = 3


class JumpCommand(CommandTerm):
  cfg: JumpCommandCfg

  def __init__(self, cfg: JumpCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    n, device = self.num_envs, self.device
    self.cmd = torch.zeros(n, 4, device=device)
    self.phase = torch.zeros(n, dtype=torch.long, device=device)
    self.stage = torch.zeros(n, dtype=torch.long, device=device)
    """Which jump the robot is on: 0 for the first landing box."""
    self._run_start = torch.zeros(n, dtype=torch.long, device=device)
    """Episode step at which the run-up to the current jump started."""
    self.run_speed = torch.zeros(n, device=device)
    self.landing_offset = torch.zeros(n, device=device)
    self.takeoff_cmd = torch.zeros(n, 2, device=device)
    """Commanded forward and vertical speed at lift-off."""
    self.takeoff_vel = torch.zeros(n, 3, device=device)
    """World-frame trunk velocity at lift-off."""
    self.takeoff_x = torch.zeros(n, device=device)
    self.landing_x = torch.zeros(n, device=device)
    self.landing_vel = torch.zeros(n, 3, device=device)
    self.landed_steps = torch.zeros(n, dtype=torch.long, device=device)
    """Policy steps since touch-down: 1 at the touch-down step, 0 before."""
    self.trigger_x = torch.zeros(n, device=device)
    """Where the jump was triggered, along +x from the spawn point."""
    self.liftoff_now = torch.zeros(n, dtype=torch.bool, device=device)
    self.landed_now = torch.zeros(n, dtype=torch.bool, device=device)
    self.success = torch.zeros(n, dtype=torch.bool, device=device)
    """Landed and on the landing box, as of the last step."""
    self._airborne = torch.zeros(n, dtype=torch.long, device=device)
    self._first_air_vel = torch.zeros(n, 3, device=device)
    self.plan_trigger_x = torch.full((n,), torch.inf, device=device)
    self.plan_vz = torch.zeros(n, device=device)
    self._planar_noise = torch.zeros(n, 2, device=device)
    self._planar_timer = torch.zeros(n, device=device)
    self.plan_vy = torch.full((n,), torch.nan, device=device)
    self.plan_wz = torch.full((n,), torch.nan, device=device)
    """A planner's sideways speed and turn rate; NaN keeps the steering back to
    the course's centre line and heading."""
    self._foot_sites = self.robot.find_sites(cfg.foot_sites, preserve_order=True)[0]

    # The course of every terrain row, relative to its spawn point.
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator if terrain is not None else None
    rows = generator.num_rows if generator is not None else 1
    layouts = [cfg.course.layout(r / max(rows - 1, 1)) for r in range(rows)]

    def table(values) -> torch.Tensor:
      return torch.tensor(values, dtype=torch.float32, device=device)

    # By (row, jump): the edge jumped from and the box jumped onto.
    self._edge = table(
      [[lay.edge, *(pad.end for pad in lay.pads[:-1])] for lay in layouts]
    )
    self._pad_start = table([[pad.start for pad in lay.pads] for lay in layouts])
    self._pad_end = table([[pad.end for pad in lay.pads] for lay in layouts])
    self._land_end = table([[pad.land_end for pad in lay.pads] for lay in layouts])
    # By jump: the boxes sit and tilt the same way at every difficulty.
    pads = layouts[0].pads
    self.num_jumps = len(pads)
    self._pad_half_width = pads[0].half_width
    self._pad_y = table([pad.y for pad in pads])
    self._pad_normal = table([[row[2] for row in pad.tilt] for pad in pads])

    for name in ("jumped", "takeoff_vz_error", "on_pad"):
      self.metrics[name] = torch.zeros(n, device=device)

  @property
  def command(self) -> torch.Tensor:
    return self.cmd

  # Course geometry for each environment.

  def _levels(self) -> torch.Tensor:
    terrain = self._env.scene.terrain
    levels = getattr(terrain, "terrain_levels", None)
    if levels is None:
      return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    return levels

  def course(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The current jump's edge and the start and end of where to land on its
    box, along +x from each spawn point."""
    at = (self._levels(), self.stage)
    return self._edge[at], self._pad_start[at], self._land_end[at]

  def landing_region(self) -> tuple[torch.Tensor, ...]:
    """Where to land and stop on the current jump's box: x from, x to, y from,
    y to, relative to each spawn point."""
    _, x0, x1 = self.course()
    y = self._pad_y[self.stage]
    return x0, x1, y - self._pad_half_width, y + self._pad_half_width

  def position(self) -> torch.Tensor:
    """Trunk position relative to the spawn point (the top of the long box)."""
    return self.robot.data.root_link_pos_w - self._env.scene.env_origins

  def set_plan(
    self,
    run_speed: torch.Tensor,
    trigger_x: torch.Tensor,
    vz: torch.Tensor,
    env_ids: torch.Tensor | None = None,
    vy: torch.Tensor | None = None,
    wz: torch.Tensor | None = None,
  ) -> None:
    """The planner's run-up speed, trigger point (along +x from the spawn point)
    and take-off speed, and optionally its sideways speed and turn rate. The
    run-up speed and the trigger take effect while the robot is still running."""
    ids = slice(None) if env_ids is None else env_ids
    self.run_speed[ids] = run_speed
    self.plan_trigger_x[ids] = trigger_x
    self.plan_vz[ids] = vz
    if vy is not None:
      self.plan_vy[ids] = vy
    if wz is not None:
      self.plan_wz[ids] = wz

  def copy_state(
    self, src: JumpCommand, src_ids: torch.Tensor, dst_ids: torch.Tensor
  ) -> None:
    """Copy the per-environment state of `src`'s environments `src_ids` into
    this term's environments `dst_ids`, e.g. into a planner's copies."""
    for name, value in vars(self).items():
      other = getattr(src, name, None)
      if (
        isinstance(value, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and value.dim() > 0
        and value.shape[0] == self.num_envs
        and other.shape[0] == src.num_envs
      ):
        value[dst_ids] = other[src_ids]

  def on_pad(self) -> torch.Tensor:
    """Trunk above the current jump's landing box and not below its top."""
    at = (self._levels(), self.stage)
    pad_start, pad_end = self._pad_start[at], self._pad_end[at]
    pos = self.position()
    dx = pos[:, 0] - (pad_start + pad_end) / 2
    dy = pos[:, 1] - self._pad_y[self.stage]
    # The top under the trunk, from the tilted top's normal.
    nx, ny, nz = self._pad_normal[self.stage].unbind(-1)
    top = -(nx * dx + ny * dy) / nz
    return (
      (pos[:, 0] > pad_start)
      & (pos[:, 0] < pad_end)
      & (dy.abs() < self._pad_half_width)
      & (pos[:, 2] > 0.1 + top)
    )

  def _feet_over_pad(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Whether each foot is over the current jump's landing box, (N, feet), and
    its height above the plane of the box's top."""
    at = (self._levels(), self.stage)
    pad_start, pad_end = self._pad_start[at][:, None], self._pad_end[at][:, None]
    feet = self.robot.data.site_pos_w[:, self._foot_sites]
    feet = feet - self._env.scene.env_origins[:, None]
    dx = feet[..., 0] - (pad_start + pad_end) / 2
    dy = feet[..., 1] - self._pad_y[self.stage][:, None]
    nx, ny, nz = self._pad_normal[self.stage][:, None].unbind(-1)
    over = (
      (feet[..., 0] > pad_start)
      & (feet[..., 0] < pad_end)
      & (dy.abs() < self._pad_half_width)
    )
    return over, feet[..., 2] + (nx * dx + ny * dy) / nz

  def feet_on_pad(self, below: float = 0.05) -> torch.Tensor:
    """Every foot over the current jump's landing box and no more than `below`
    under its top, m: none hanging off an edge."""
    over, above = self._feet_over_pad()
    return (over & (above > -below)).all(dim=-1)

  def foot_hanging(self, below: float = 0.05) -> torch.Tensor:
    """Landed with a foot more than `below` under the landing box's top, m: off
    one of its edges."""
    _, above = self._feet_over_pad()
    return (self.phase == JumpPhase.LANDED) & (above < -below).any(dim=-1)

  def at_rest(self, after: float = 0.5, speed: float = 0.3) -> torch.Tensor:
    """Landed on the current jump's box, with every foot on it, at least `after`
    seconds ago and now slower than `speed`, m/s: ready for `next_jump`, if a
    box follows."""
    planar = self.robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    return (
      self.success
      & self.feet_on_pad()
      & (self.landed_steps * self._env.step_dt >= after)
      & (planar < speed)
      & (self.stage < self.num_jumps - 1)
    )

  def next_jump(self, env_ids: torch.Tensor) -> None:
    """Start the run-up to the next landing box, from the box landed on."""
    self.stage[env_ids] += 1
    self._run_start[env_ids] = self._env.episode_length_buf[env_ids]
    self._start_run(env_ids)

  def _gravity(self) -> torch.Tensor:
    name = self.cfg.physics_event
    events = self._env.event_manager
    if name is not None and any(
      name in names for names in events.active_terms.values()
    ):
      term = events.get_term_cfg(name).func
      gravity = getattr(term, "gravity", None)
      if gravity is not None:
        return gravity
    return torch.full((self.num_envs,), NOMINAL_GRAVITY, device=self.device)

  def _flight_distance(self) -> torch.Tensor:
    """Trunk travel from lift-off to touch-down that the coach aims for."""
    edge, pad_start, _ = self.course()
    takeoff = edge - self.cfg.takeoff_before_edge
    return pad_start + self.landing_offset - takeoff

  # Command term interface.

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """A new episode: back to the first jump."""
    self.stage[env_ids] = 0
    self._run_start[env_ids] = 0
    self._start_run(env_ids)

  def _start_run(self, env_ids: torch.Tensor) -> None:
    """Back to running, with a new speed and landing point."""
    cfg = self.cfg
    n = len(env_ids)
    r = torch.rand(n, device=self.device)
    self.phase[env_ids] = JumpPhase.RUN
    lo, hi = cfg.landing_offset
    self.landing_offset[env_ids] = lo + (hi - lo) * torch.rand(n, device=self.device)
    # Fast enough that the jump needs at most the top take-off speed.
    longest = 2 * cfg.vz_range[1] / NOMINAL_GRAVITY
    slowest = self._flight_distance()[env_ids] / longest
    lo, hi = cfg.run_speed
    self.run_speed[env_ids] = torch.maximum(lo + (hi - lo) * r, slowest).clamp(max=hi)
    if not cfg.coach:  # Stand still until the planner sets a plan.
      self.run_speed[env_ids] = 0.0
      self.plan_trigger_x[env_ids] = torch.inf
      self.plan_vz[env_ids] = 0.0
      self.plan_vy[env_ids] = torch.nan
      self.plan_wz[env_ids] = torch.nan
    self._planar_noise[env_ids] = 0.0
    self._planar_timer[env_ids] = 0.0
    self.takeoff_cmd[env_ids] = 0.0
    self.takeoff_vel[env_ids] = 0.0
    self._airborne[env_ids] = 0
    self._first_air_vel[env_ids] = 0.0
    self.liftoff_now[env_ids] = False
    self.landed_now[env_ids] = False
    self.landed_steps[env_ids] = 0
    self.success[env_ids] = False

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    assert isinstance(env_ids, torch.Tensor)
    jumped = self.phase[env_ids] >= JumpPhase.FLIGHT
    self.metrics["jumped"][env_ids] = jumped.float()
    self.metrics["on_pad"][env_ids] = self.success[env_ids].float()
    error = (self.takeoff_vel[env_ids, 2] - self.takeoff_cmd[env_ids, 1]).abs()
    self.metrics["takeoff_vz_error"][env_ids] = torch.where(jumped, error, 0.0)
    return super().reset(env_ids)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    cfg = self.cfg
    if env_ids is not None:
      # Reset path: freshly reset environments start running from rest.
      self.cmd[env_ids] = 0.0
      return
    pos = self.position()
    vel = self.robot.data.root_link_lin_vel_w
    edge, _, _ = self.course()
    sensor: ContactSensor = self._env.scene[cfg.contact_sensor]
    assert sensor.data.found is not None
    in_air = (sensor.data.found == 0).all(dim=-1)
    self.liftoff_now[:] = False
    self.landed_now[:] = False

    # Run -> take-off when the trunk reaches the trigger point.
    running = self.phase == JumpPhase.RUN
    speed = vel[:, 0].clamp(min=0.5)
    if cfg.coach:
      trigger = edge - cfg.takeoff_before_edge - speed * cfg.push_time
    else:
      trigger = self.plan_trigger_x
    start = running & (pos[:, 0] >= trigger)
    if start.any():
      if cfg.coach:
        flight_time = self._flight_distance() / speed
        vz = self._gravity() * flight_time / 2
        vz = vz * (1 + cfg.vz_noise * (2 * torch.rand_like(vz) - 1))
      else:
        vz = self.plan_vz
      vz = vz.clamp(*cfg.vz_range)
      self.trigger_x[start] = pos[start, 0]
      self.takeoff_cmd[start, 0] = speed[start]
      self.takeoff_cmd[start, 1] = vz[start]
      self.phase[start] = JumpPhase.TAKEOFF

    # Take-off -> flight once every foot has been off the ground for a few steps
    # and the trunk left rising: a jump, not the short flight of a running gait.
    # The take-off velocity is the one at the first step in the air.
    self._airborne = torch.where(in_air, self._airborne + 1, 0)
    first = self._airborne == 1
    self._first_air_vel[first] = vel[first]
    lift = (
      (self.phase == JumpPhase.TAKEOFF)
      & (self._airborne >= cfg.liftoff_steps)
      & (self._first_air_vel[:, 2] >= cfg.liftoff_vz)
    )
    self.liftoff_now[:] = lift
    self.takeoff_vel[lift] = self._first_air_vel[lift]
    self.takeoff_x[lift] = pos[lift, 0]
    self.phase[lift] = JumpPhase.FLIGHT

    # Flight -> landed at the first touch-down past the edge. A foot still over
    # the take-off box, like a hind foot scraping its edge just after lift-off,
    # does not end the flight.
    origin_x = self._env.scene.env_origins[:, None, 0]
    feet_x = self.robot.data.site_pos_w[:, self._foot_sites, 0] - origin_x
    past_edge = feet_x > (edge + cfg.touchdown_past_edge)[:, None]
    touching = ((sensor.data.found > 0) & past_edge).any(dim=-1)
    land = (self.phase == JumpPhase.FLIGHT) & touching & ~lift
    self.landed_now[:] = land
    self.landing_x[land] = pos[land, 0]
    self.landing_vel[land] = vel[land]
    self.phase[land] = JumpPhase.LANDED
    landed = self.phase == JumpPhase.LANDED
    self.landed_steps = torch.where(landed, self.landed_steps + 1, 0)
    self.success[:] = (self.phase == JumpPhase.LANDED) & self.on_pad()

    if cfg.coach and max(cfg.planar_noise) > 0.0:
      self._planar_timer -= self._env.step_dt
      due = self._planar_timer <= 0.0
      if due.any():
        k = int(due.sum())
        lo, hi = cfg.planar_noise_time
        self._planar_timer[due] = lo + (hi - lo) * torch.rand(k, device=self.device)
        size = torch.tensor(cfg.planar_noise, device=self.device)
        draw = (2 * torch.rand(k, 2, device=self.device) - 1) * size
        self._planar_noise[due] = draw

    # The command for each phase.
    steps = self._env.episode_length_buf - self._run_start
    run = torch.minimum(self.run_speed, cfg.run_accel * steps * self._env.step_dt)
    jumping = (self.phase == JumpPhase.TAKEOFF) | (self.phase == JumpPhase.FLIGHT)
    landed = self.phase == JumpPhase.LANDED
    vx = torch.where(jumping, self.takeoff_cmd[:, 0], run)
    vx = torch.where(landed, 0.0, vx)
    heading = self.robot.data.heading_w
    self.cmd[:, 0] = vx
    # The coach steers back to the centre line and heading; in training it can
    # add random sideways and turning commands, held for a random time, so the
    # policy learns to follow them.
    noise = self._planar_noise * (self.phase == JumpPhase.RUN).float()[:, None]
    vy = (-cfg.steer_lateral * pos[:, 1] + noise[:, 0]).clamp(
      -cfg.vy_limit, cfg.vy_limit
    )
    wz = (-cfg.steer_yaw * heading + noise[:, 1]).clamp(-cfg.wz_limit, cfg.wz_limit)
    if not cfg.coach:
      vy = torch.where(self.plan_vy.isnan(), vy, self.plan_vy)
      wz = torch.where(self.plan_wz.isnan(), wz, self.plan_wz)
    self.cmd[:, 1] = vy
    self.cmd[:, 2] = wz
    self.cmd[:, 3] = torch.where(jumping, self.takeoff_cmd[:, 1], 0.0)


@dataclass(kw_only=True)
class JumpCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  course: BoxJumpCourseCfg
  resampling_time_range: tuple[float, float] = (1e9, 1e9)
  """One command plan per episode."""
  run_speed: tuple[float, float] = (1.5, 3.0)
  """Run-up speed, raised where needed so the jump stays within `vz_range`."""
  run_accel: float = 2.0
  """How fast the commanded run-up speed ramps up from rest, in m/s^2."""
  vz_range: tuple[float, float] = (0.5, 2.0)
  vz_noise: float = 0.1
  """Relative noise on the commanded take-off speed, so the policy learns to
  follow the command rather than the course."""
  push_time: float = 0.12
  """The coach's guess of the time from the trigger to lift-off, in s."""
  takeoff_before_edge: float = 0.05
  """Where the coach wants the trunk at lift-off, in metres before the edge."""
  landing_offset: tuple[float, float] = (0.05, 0.3)
  """Where the coach aims the trunk at touch-down, in metres past the start of
  the landing box."""
  liftoff_steps: int = 3
  liftoff_vz: float = 0.25
  """A lift-off: every foot off the ground for `liftoff_steps` policy steps, and
  the trunk rising at least this fast (m/s) when they left."""
  coach: bool = True
  """False: a planner sets the plan through `JumpCommand.set_plan`."""
  steer_lateral: float = 1.0
  steer_yaw: float = 1.5
  vy_limit: float = 0.4
  """Largest sideways command, m/s."""
  wz_limit: float = 0.6
  """Largest turn-rate command, rad/s."""
  planar_noise: tuple[float, float] = (0.0, 0.0)
  """Largest random sideways (m/s) and turn-rate (rad/s) commands the coach adds
  on the run-up."""
  planar_noise_time: tuple[float, float] = (0.5, 1.5)
  """How long each random sideways and turning command is held, s."""
  physics_event: str | None = "physics_change"
  """Event whose `gravity` the coach uses. Nominal gravity without one."""
  contact_sensor: str = "feet_ground_contact"
  foot_sites: tuple[str, ...] = ("FR", "FL", "RR", "RL")
  """Sites at the feet, in the order of the contact sensor's feet."""
  touchdown_past_edge: float = 0.05
  """A foot in contact ends the flight only this far past the edge, in m."""

  def build(self, env: ManagerBasedRlEnv) -> JumpCommand:
    return JumpCommand(self, env)
