"""The box jump's learned residual at run time.

`mppi.learn_jump_residual` learns the features offline. Here they are used:
`OnlineResidual` keeps one set of coefficients per robot, fitted by ridge
regression on the residuals measured so far, and turns features and
coefficients back into the acceleration the nominal simulator lacks, which the
planner adds to its simulated copies.

Everything the features see exists in a simulated copy as well as on the robot:
the state at the start of a policy step, the action, and the foot forces the
nominal simulator computes during that step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply
from mppi.learn_jump_residual import (
  CLIP,
  ROW_WEIGHT,
  JumpResidualFeatures,
  feature_inputs,
  scaled,
  to_trunk,
)


def velocity(robot: Entity) -> torch.Tensor:
  """Trunk linear and angular velocity (world) and joint velocities, (B, 18)."""
  d = robot.data
  return torch.cat([d.root_link_lin_vel_w, d.root_link_ang_vel_w, d.joint_vel], dim=-1)


@dataclass
class StepStart:
  """What the features need of a robot at the start of a policy step."""

  joint_pos: torch.Tensor
  vel: torch.Tensor
  quat: torch.Tensor
  gravity_b: torch.Tensor
  action: torch.Tensor

  @classmethod
  def of(cls, robot: Entity, action: torch.Tensor) -> StepStart:
    d = robot.data
    return cls(
      joint_pos=(d.joint_pos - d.default_joint_pos).clone(),
      vel=velocity(robot),
      quat=d.root_link_quat_w.clone(),
      gravity_b=d.projected_gravity_b.clone(),
      action=action.clone(),
    )

  def inputs(self, foot_force: torch.Tensor) -> torch.Tensor:
    """The features' inputs, given the nominal simulator's foot forces during
    the step, (B, feet, 3) in world axes."""
    return feature_inputs(
      self.joint_pos, self.vel, self.quat, self.gravity_b, self.action, foot_force
    )


class OnlineResidual:
  """Learned features with coefficients fitted online, one set per robot."""

  def __init__(
    self,
    features: JumpResidualFeatures,
    num_robots: int,
    strength: float = 1.0,
    joints: bool = True,
    forgetting: float = 1.0,
  ) -> None:
    self.features = features
    self.strength = strength
    self.forgetting = forgetting
    """What a measurement's weight is multiplied by at each later one: 1 keeps
    every measurement, less follows a change. 1 - 1/n remembers about n steps."""
    self.joints = joints
    """Whether the correction moves the joints too, or the trunk alone."""
    p, dev = features.num_coef, features.out_scale.device
    self._gram = torch.zeros(num_robots, p, p, device=dev)
    self._rhs = torch.zeros(num_robots, p, device=dev)
    self._eye = torch.eye(p, device=dev)
    self.coef = torch.zeros(num_robots, p, device=dev)
    self.steps = torch.zeros(num_robots, dtype=torch.long, device=dev)
    """Measured steps each robot's coefficients are fitted on."""

  def reset(self) -> None:
    """Forget every measurement: the nominal simulator again."""
    self._gram.zero_()
    self._rhs.zero_()
    self.coef.zero_()
    self.steps.zero_()

  @torch.no_grad()
  def update(
    self,
    start: StepStart,
    foot_force: torch.Tensor,
    acc: torch.Tensor,
    use: torch.Tensor,
  ) -> None:
    """Take in one policy step of every robot: `acc` (N, 18) is how much more
    the robot accelerated than the nominal simulator did from the same state
    with the same action, in world axes. Robots not in `use` (N,) keep their
    coefficients."""
    phi = self.features(start.inputs(foot_force))  # (N, 18, P).
    y = scaled(self.features, to_trunk(start.quat, acc))
    w = use[:, None].float() * ROW_WEIGHT.to(y)  # (N, 18).
    weighted = phi * w[..., None]
    keep = torch.where(use, self.forgetting, 1.0)
    self._gram = keep[:, None, None] * self._gram + weighted.transpose(-1, -2) @ phi
    self._rhs = keep[:, None] * self._rhs + (weighted * y[..., None]).sum(dim=1)
    self.steps += use.long()
    self.coef = torch.linalg.solve(self._gram + self.strength * self._eye, self._rhs)

  @torch.no_grad()
  def acceleration(
    self, start: StepStart, foot_force: torch.Tensor, coef: torch.Tensor
  ) -> torch.Tensor:
    """The acceleration (B, 18) the nominal simulator lacks over the step, in
    world axes, for coefficients `coef` (B, P)."""
    phi = self.features(start.inputs(foot_force))
    out = (phi @ coef[..., None]).squeeze(-1).clamp(-CLIP, CLIP)
    out = out * self.features.out_scale
    lin = quat_apply(start.quat, out[..., 0:3])
    ang = quat_apply(start.quat, out[..., 3:6])
    joints = out[..., 6:] if self.joints else torch.zeros_like(out[..., 6:])
    return torch.cat([lin, ang, joints], dim=-1)
