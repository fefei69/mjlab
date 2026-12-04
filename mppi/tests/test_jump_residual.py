"""The box jump's online residual: fitting coefficients, and forgetting."""

import torch

from mppi.jump_residual import OnlineResidual, StepStart
from mppi.learn_jump_residual import JumpResidualFeatures


def _step(n: int) -> tuple[StepStart, torch.Tensor]:
  """A random start of a policy step for `n` robots, and their foot forces."""
  quat = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
  gravity_b = torch.nn.functional.normalize(torch.randn(n, 3), dim=-1)
  start = StepStart(
    joint_pos=0.3 * torch.randn(n, 12),
    vel=torch.randn(n, 18),
    quat=quat,
    gravity_b=gravity_b,
    action=torch.randn(n, 12),
  )
  return start, 20.0 * torch.randn(n, 4, 3)


def _coef_after_a_change(forgetting: float) -> tuple[torch.Tensor, torch.Tensor]:
  """Coefficients fitted on 150 steps of one residual and then 25 of another,
  and the second residual's coefficients."""
  torch.manual_seed(0)
  features = JumpResidualFeatures(num_learned=4, hidden=16).eval()
  n = 3
  residual = OnlineResidual(features, n, strength=1e-3, forgetting=forgetting)
  first = 0.05 * torch.randn(n, features.num_coef)
  second = 0.05 * torch.randn(n, features.num_coef)
  use = torch.ones(n, dtype=torch.bool)
  for step in range(175):
    start, force = _step(n)
    coef = first if step < 150 else second
    residual.update(start, force, residual.acceleration(start, force, coef), use)
  return residual.coef, second


def test_forgetting_follows_a_change_of_the_residual() -> None:
  kept, target = _coef_after_a_change(forgetting=1.0)
  forgot, _ = _coef_after_a_change(forgetting=0.9)
  error_kept = (kept - target).norm(dim=-1)
  error_forgot = (forgot - target).norm(dim=-1)
  assert bool((error_forgot < 0.3 * error_kept).all()), (error_kept, error_forgot)


def test_robots_not_in_use_keep_their_measurements() -> None:
  torch.manual_seed(0)
  features = JumpResidualFeatures(num_learned=4, hidden=16).eval()
  residual = OnlineResidual(features, 2, forgetting=0.5)
  both = torch.ones(2, dtype=torch.bool)
  start, force = _step(2)
  acc = torch.randn(2, 18)
  residual.update(start, force, acc, both)
  before = residual.coef.clone()
  only_first = torch.tensor([True, False])
  start, force = _step(2)
  residual.update(start, force, torch.randn(2, 18), only_first)
  assert torch.allclose(residual.coef[1], before[1], atol=1e-6)
  assert not torch.allclose(residual.coef[0], before[0], atol=1e-6)
