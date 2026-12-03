"""Rapid motor adaptation (RMA; Kumar et al., RSS 2021) for the jump policy.

Phase 1 trains, with PPO, a base policy that sees the current observations and
a latent, and an encoder that produces the latent from the true values of what
the task randomizes (the "env_factors" observations). Phase 2 trains an
adaptation module that estimates the latent from the last half second of what
the robot sensed and did (the "history" observations), by regression on the
encoder's output (`mppi/train_jump_adaptation.py`). The deployed policy is the
base policy with the adaptation module's estimate.

One network holds both ways of producing the latent, so a checkpoint of either
phase loads into either class:

- `RmaTeacher`: the latent comes from the true values. The actor of phase 1.
- `RmaStudent`: the latent comes from the history. The actor that is deployed.
"""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from tensordict import TensorDict
from torch import nn

FACTORS_GROUP = "env_factors"
HISTORY_GROUP = "history"
LATENT_DIM = 8
ENCODER_DIMS = (256, 128)
EMBED_DIM = 32


def _group(obs: TensorDict, name: str) -> torch.Tensor:
  value = obs[name]
  assert isinstance(value, torch.Tensor), (name, type(value))
  return value


class AdaptationModule(nn.Module):
  """The latent estimated from a history (B, steps, channels): an embedding of
  each step, three 1-D convolutions over time, and a linear layer. The paper's
  network, with the first convolution's kernel and stride (8 and 4 there, for
  50 steps) set for 25 steps: 5 and 2."""

  def __init__(self, channels: int, steps: int, latent_dim: int):
    super().__init__()
    self.embed = nn.Sequential(
      nn.Linear(channels, EMBED_DIM),
      nn.ELU(),
      nn.Linear(EMBED_DIM, EMBED_DIM),
      nn.ELU(),
    )
    self.convs = nn.Sequential(
      nn.Conv1d(EMBED_DIM, EMBED_DIM, kernel_size=5, stride=2),
      nn.ELU(),
      nn.Conv1d(EMBED_DIM, EMBED_DIM, kernel_size=5),
      nn.ELU(),
      nn.Conv1d(EMBED_DIM, EMBED_DIM, kernel_size=5),
      nn.ELU(),
    )
    with torch.no_grad():
      width = self.convs(torch.zeros(1, EMBED_DIM, steps)).numel()
    self.head = nn.Linear(width, latent_dim)

  def forward(self, history: torch.Tensor) -> torch.Tensor:
    x = self.embed(history).transpose(1, 2)  # (B, EMBED_DIM, steps).
    return self.head(self.convs(x).flatten(1))


class RmaTeacher(MLPModel):
  """The base policy with the latent encoded from the true values.

  The actor's observation set must list the two extra groups; every other
  group in it is the base policy's own input."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    activation: str = "elu",
    **kwargs,
  ) -> None:
    super().__init__(
      obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs
    )
    factors, history = _group(obs, FACTORS_GROUP), _group(obs, HISTORY_GROUP)
    assert factors.dim() == 2 and history.dim() == 3, (factors.shape, history.shape)
    self.factor_normalizer = EmpiricalNormalization(factors.shape[-1])
    self.factor_encoder = MLP(factors.shape[-1], LATENT_DIM, ENCODER_DIMS, activation)
    self.history_normalizer = EmpiricalNormalization(history.shape[-1])
    self.adaptation = AdaptationModule(history.shape[-1], history.shape[-2], LATENT_DIM)

  def encode(self, obs: TensorDict) -> torch.Tensor:
    """The latent from the true values."""
    return self.factor_encoder(self.factor_normalizer(_group(obs, FACTORS_GROUP)))

  def adapt(self, obs: TensorDict) -> torch.Tensor:
    """The latent estimated from the history."""
    return self.adaptation(self.history_normalizer(_group(obs, HISTORY_GROUP)))

  def latent(self, obs: TensorDict) -> torch.Tensor:
    return self.encode(obs)

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    state = super().get_latent(obs, masks, hidden_state)
    return torch.cat([state, self.latent(obs)], dim=-1)

  def update_normalization(self, obs: TensorDict) -> None:
    super().update_normalization(obs)
    if self.obs_normalization:
      self.factor_normalizer.update(_group(obs, FACTORS_GROUP))
      self.history_normalizer.update(_group(obs, HISTORY_GROUP).flatten(0, 1))

  def as_jit(self) -> nn.Module:
    raise NotImplementedError("Export of the RMA actor is not written.")

  def as_onnx(self) -> nn.Module:
    raise NotImplementedError("Export of the RMA actor is not written.")

  def _get_obs_dim(
    self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
  ) -> tuple[list[str], int]:
    extra = (FACTORS_GROUP, HISTORY_GROUP)
    missing = [g for g in extra if g not in obs_groups[obs_set]]
    assert not missing, f"The '{obs_set}' observation set lacks {missing}."
    own = [g for g in obs_groups[obs_set] if g not in extra]
    return super()._get_obs_dim(obs, {obs_set: own}, obs_set)

  def _get_latent_dim(self) -> int:
    return self.obs_dim + LATENT_DIM


class RmaStudent(RmaTeacher):
  """The base policy with the latent estimated from the history."""

  def latent(self, obs: TensorDict) -> torch.Tensor:
    return self.adapt(obs)
