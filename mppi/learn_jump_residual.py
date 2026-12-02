"""Learn the features of the box jump's residual offline, as Neural-Fly does.

The residual collected by `mppi.collect_jump_residual` is the acceleration the
nominal simulator does not explain: 18 numbers per policy step, the trunk's
linear and angular part (here in the trunk's frame) and the 12 joints. It is
modelled as `s * (F(x) a)`: features F shared by every condition a robot can be
in, coefficients a for the condition it is in now, and a fixed scale s per
output. F is a small network of the robot's state at the start of the step, its
action, and the foot forces the nominal simulator computes during the step:
all of them exist in a planner's simulated copy, so the features can be
evaluated there as well as on the robot. Next to the learned features F has
three fixed ones, a constant acceleration of the trunk along each world axis
(Neural-Fly's constant feature): a steady push of a kind never trained on.

F is trained so that, for every episode, the coefficients fitted by ridge
regression on the run-up predict the residual of the take-off, the flight and
the landing (Neural-Fly's DAIML without its adversarial term). The run-up is
all the planner has before it must commit to a jump, so this is the link from
what can be measured to what has to be predicted.

  uv run python -m mppi.learn_jump_residual \
    --train logs/mppi/jump_residual_train.pt --test logs/mppi/jump_residual_test.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from mjlab.tasks.box_jump.mdp import JumpPhase
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

NUM_OUT = 18
GROUPS = {
  "trunk linear": slice(0, 3),
  "trunk angular": slice(3, 6),
  "joints": slice(6, 18),
}
UNITS = {"trunk linear": "m/s^2", "trunk angular": "rad/s^2", "joints": "rad/s^2"}
# The trunk decides where the robot lands: its six outputs count as much as the
# twelve joints together, twice over.
ROW_WEIGHT = torch.tensor([2.0] * 6 + [0.5] * 12)
LANDED_STEPS = 40  # Steps after touch-down that count as the landing, 0.8 s.
CLIP = 30.0  # Scaled residuals are clipped here: the rarest touch-down spikes.
NUM_IN = 57  # Inputs of the network within `feature_inputs`.
GRAVITY_IN = slice(30, 33)  # Gravity's direction within `feature_inputs`.
AXES_IN = slice(57, 66)  # The world's axes in the trunk's frame, after them.
NUM_FIXED = 3  # Fixed features: a constant trunk acceleration per world axis.


def to_trunk(quat: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
  """(..., 18) with the trunk's linear and angular part rotated from world axes
  into the trunk's frame; the joints are left as they are."""
  lin = quat_apply_inverse(quat, vel[..., 0:3])
  ang = quat_apply_inverse(quat, vel[..., 3:6])
  return torch.cat([lin, ang, vel[..., 6:]], dim=-1)


def feature_inputs(
  joint_pos: torch.Tensor,
  vel: torch.Tensor,
  quat: torch.Tensor,
  gravity_b: torch.Tensor,
  action: torch.Tensor,
  foot_force: torch.Tensor,
) -> torch.Tensor:
  """What the features see, (..., 66). For the network, 57: joint positions
  (from default), the velocity in the trunk's frame, gravity's direction in
  that frame, the action, and the feet's contact forces in that frame (the
  nominal simulator's, during the step). For the fixed features, 9: the world's
  x, y and z axes in the trunk's frame."""
  force = quat_apply_inverse(
    quat[..., None, :].expand(*foot_force.shape[:-1], 4), foot_force
  )
  eye = torch.eye(3, device=quat.device).expand(*quat.shape[:-1], 3, 3)
  axes = quat_apply_inverse(quat[..., None, :].expand(*eye.shape[:-1], 4), eye)
  return torch.cat(
    [
      joint_pos,
      to_trunk(quat, vel),
      gravity_b,
      action,
      force.flatten(-2),
      axes.flatten(-2),
    ],
    dim=-1,
  )


class JumpResidualFeatures(nn.Module):
  """F(x): inputs (..., 66) to a (..., 18, P) matrix, with its scales. The
  first `num_learned` columns are a network's; the last three are a constant
  acceleration of the trunk along the world's x, y and z, 1 m/s^2 each."""

  in_mean: torch.Tensor
  in_std: torch.Tensor
  out_scale: torch.Tensor

  def __init__(self, num_learned: int = 8, hidden: int = 128) -> None:
    super().__init__()
    self.num_learned = num_learned
    self.num_coef = num_learned + NUM_FIXED
    self.hidden = hidden
    self.net = nn.Sequential(
      nn.Linear(NUM_IN, hidden),
      nn.Tanh(),
      nn.Linear(hidden, hidden),
      nn.Tanh(),
      nn.Linear(hidden, NUM_OUT * num_learned),
    )
    self.register_buffer("in_mean", torch.zeros(NUM_IN))
    self.register_buffer("in_std", torch.ones(NUM_IN))
    self.register_buffer("out_scale", torch.ones(NUM_OUT))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    out = self.net((x[..., :NUM_IN] - self.in_mean) / self.in_std)
    learned = out.reshape(*out.shape[:-1], NUM_OUT, self.num_learned)
    # Column i: world axis i in the trunk's frame, on the trunk's linear rows.
    axes = x[..., AXES_IN].reshape(*x.shape[:-1], 3, 3).transpose(-1, -2)
    fixed = torch.zeros(*x.shape[:-1], NUM_OUT, NUM_FIXED, device=x.device)
    fixed[..., 0:3, :] = axes / self.out_scale[0:3, None]
    return torch.cat([learned, fixed], dim=-1)

  def save(self, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"num_learned": self.num_learned, "hidden": self.hidden}
    torch.save({"cfg": cfg, "state": self.state_dict()}, path)

  @classmethod
  def load(cls, path: Path, device: torch.device | str = "cpu") -> JumpResidualFeatures:
    blob = torch.load(path, map_location=device)
    model = cls(**blob["cfg"]).to(device)
    model.load_state_dict(blob["state"])
    return model.eval()


@dataclass
class Episodes:
  """Episodes (E, S, ...): inputs, residual in the trunk's frame, and which
  steps are the run-up (support) and the jump (query)."""

  x: torch.Tensor
  y: torch.Tensor
  support: torch.Tensor
  query: torch.Tensor
  phase: torch.Tensor
  quat: torch.Tensor
  dt: float
  gravity: torch.Tensor
  friction: torch.Tensor

  def __len__(self) -> int:
    return self.x.shape[0]


def load_episodes(path: Path, device: torch.device | str) -> Episodes:
  d = torch.load(path, map_location=device)
  steps = int(d["steps_per_round"])
  x = feature_inputs(
    d["joint_pos"],
    d["vel"],
    d["quat"],
    d["gravity_b"],
    d["action"],
    d["twin_foot_force"],
  )
  y = to_trunk(d["quat"], d["residual"])

  def episodes(t: torch.Tensor) -> torch.Tensor:
    """(R * S, B, ...) to (R * B, S, ...)."""
    r, b = t.shape[0] // steps, t.shape[1]
    t = t.reshape(r, steps, b, *t.shape[2:]).transpose(1, 2)
    return t.reshape(r * b, steps, *t.shape[3:])

  phase, valid = episodes(d["phase"]), episodes(d["valid"])
  landed = phase == JumpPhase.LANDED
  jump = (phase == JumpPhase.TAKEOFF) | (phase == JumpPhase.FLIGHT)
  jump |= landed & (landed.cumsum(dim=1) <= LANDED_STEPS)
  return Episodes(
    x=episodes(x),
    y=episodes(y),
    support=valid & (phase == JumpPhase.RUN),
    query=valid & jump,
    phase=phase,
    quat=episodes(d["quat"]),
    dt=float(d["dt"]),
    gravity=episodes(d["true_gravity"])[:, 0],
    friction=episodes(d["true_friction"])[:, 0],
  )


def ridge(
  phi: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, strength: float = 1.0
) -> torch.Tensor:
  """Coefficients (E, P) of each episode: phi (E, S, 18, P), scaled residual y
  (E, S, 18), fitted on the steps in mask (E, S)."""
  w = (mask[..., None].float() * ROW_WEIGHT.to(y))[..., None]  # (E, S, 18, 1).
  eye = torch.eye(phi.shape[-1], device=y.device)
  a_mat = (phi * w).flatten(1, 2).transpose(-1, -2) @ phi.flatten(1, 2) + strength * eye
  b_vec = ((phi * w).flatten(1, 2) * y.flatten(1, 2)[..., None]).sum(dim=1)
  return torch.linalg.solve(a_mat, b_vec)


def fit_scales(model: JumpResidualFeatures, data: Episodes) -> None:
  """Input mean and spread, and per output the usual size of the residual."""
  used = data.support | data.query
  x, y = data.x[used][:, :NUM_IN], data.y[used]
  model.in_mean.copy_(x.mean(dim=0))
  model.in_std.copy_(x.std(dim=0).clamp(min=1e-3))
  # Touch-down spikes are rare and huge: measure the size without the top 1%.
  top = (
    y.abs().quantile(0.99, dim=0)
    if y.shape[0] < 2**24
    else y[:: y.shape[0] // 2**23 + 1].abs().quantile(0.99, dim=0)
  )
  model.out_scale.copy_(y.clamp(-top, top).square().mean(dim=0).sqrt().clamp(min=1e-3))


def scaled(model: JumpResidualFeatures, y: torch.Tensor) -> torch.Tensor:
  return (y / model.out_scale).clamp(-CLIP, CLIP)


def train(
  model: JumpResidualFeatures, data: Episodes, steps: int, batch: int = 256
) -> None:
  """Meta-train F: coefficients fitted on the run-up predict the jump."""
  ok = (data.support.sum(dim=1) >= 40) & (data.query.sum(dim=1) >= 10)
  ids = ok.nonzero().squeeze(-1)
  opt = torch.optim.Adam(model.parameters(), lr=1e-3)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  weight = ROW_WEIGHT.to(data.y)
  for step in range(steps):
    pick = ids[torch.randint(len(ids), (batch,), device=ids.device)]
    phi, y = model(data.x[pick]), scaled(model, data.y[pick])
    coef = ridge(phi, y, data.support[pick])
    err = (phi @ coef[:, None, :, None]).squeeze(-1) - y
    m = data.query[pick][..., None].float() * weight
    loss = (
      m
      * nn.functional.huber_loss(
        err, torch.zeros_like(err), reduction="none", delta=3.0
      )
    ).sum() / m.sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 500 == 0 or step == steps - 1:
      print(f"[train] step {step:5d}  loss {loss.item():.4f}")


@torch.no_grad()
def evaluate(model: JumpResidualFeatures, data: Episodes, chunk: int = 256) -> None:
  """Error on the jump, in physical units, of: the nominal simulator alone,
  one gravity-like coefficient fitted on the run-up, the learned features with
  coefficients from the run-up, and the same features fitted on the jump itself
  (the best these features can do)."""
  ok = (data.support.sum(dim=1) >= 40) & (data.query.sum(dim=1) >= 10)
  ids = ok.nonzero().squeeze(-1)
  rows: dict[str, list[torch.Tensor]] = {}
  sums: dict[str, list[torch.Tensor]] = {}
  for start in range(0, len(ids), chunk):
    pick = ids[start : start + chunk]
    x, y = data.x[pick], scaled(model, data.y[pick])
    phi = model(x)
    sup, qry = data.support[pick], data.query[pick]
    # One coefficient: a constant acceleration along gravity, on the trunk.
    hand = torch.zeros(*y.shape, 1, device=y.device)
    hand[..., 0:3, 0] = x[..., GRAVITY_IN] / model.out_scale[0:3]
    preds = {
      "nominal": torch.zeros_like(y),
      "gravity-like, 1 coefficient": (
        hand @ ridge(hand, y, sup, 1e-3)[:, None, :, None]
      ).squeeze(-1),
      "learned, from the run-up": (phi @ ridge(phi, y, sup)[:, None, :, None]).squeeze(
        -1
      ),
      "learned, fitted on the jump": (
        phi @ ridge(phi, y, qry)[:, None, :, None]
      ).squeeze(-1),
    }
    phase = data.phase[pick]
    parts = {
      "run-up": sup,
      "take-off": qry & (phase == JumpPhase.TAKEOFF),
      "flight": qry & (phase == JumpPhase.FLIGHT),
      "landing": qry & (phase == JumpPhase.LANDED),
    }
    quat = data.quat[pick]
    for part, mask in parts.items():
      for name, pred in preds.items():
        err = (pred - y) * model.out_scale
        rows.setdefault(f"{part}|{name}", []).append(err[mask])
        # The trunk's velocity error built up over the part, in world axes.
        built = quat_apply(quat, err[..., 0:3]) * mask[..., None] * data.dt
        sums.setdefault(f"{part}|{name}", []).append(built.sum(dim=1))
  print(
    f"[eval] {len(ids)} episodes; rms error, "
    + ", ".join(f"{g} ({u})" for g, u in UNITS.items())
  )
  for key, errs in rows.items():
    part, name = key.split("|")
    e = torch.cat(errs)
    cells = "  ".join(
      f"{e[:, s].square().mean().sqrt().item():7.2f}" for s in GROUPS.values()
    )
    print(f"[eval] {part:9s} {name:28s} {cells}")
  print("[eval] trunk velocity error built up over each part, rms over episodes,")
  print("[eval] forward / sideways / vertical (m/s):")
  low = data.friction[ids] < 0.5
  for key, errs in sums.items():
    part, name = key.split("|")
    e = torch.cat(errs)
    cells = " / ".join(
      f"{e[:, i].square().mean().sqrt().item():5.3f}" for i in range(3)
    )
    slip = e[low][:, 0].square().mean().sqrt().item()
    print(f"[eval] {part:9s} {name:28s} {cells}   forward, friction < 0.5: {slip:5.3f}")


def main() -> None:
  p = argparse.ArgumentParser(description="Learn the box-jump residual's features.")
  p.add_argument("--train", type=Path, default=Path("logs/mppi/jump_residual_train.pt"))
  p.add_argument("--test", type=Path, default=Path("logs/mppi/jump_residual_test.pt"))
  p.add_argument("--num-learned", type=int, default=8, help="Learned features.")
  p.add_argument("--hidden", type=int, default=128)
  p.add_argument("--steps", type=int, default=4000)
  p.add_argument(
    "--out", type=Path, default=Path("logs/mppi/jump_residual_features.pt")
  )
  p.add_argument("--eval-only", action="store_true", help="Score a saved model.")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  torch.manual_seed(args.seed)
  if args.eval_only:
    model = JumpResidualFeatures.load(args.out, args.device)
    evaluate(model, load_episodes(args.test, args.device))
    return
  train_set = load_episodes(args.train, args.device)
  model = JumpResidualFeatures(args.num_learned, args.hidden)
  model = model.to(args.device)
  fit_scales(model, train_set)
  print(
    "[scale] residual size per output:", [round(v, 2) for v in model.out_scale.tolist()]
  )
  train(model, train_set, args.steps)
  model.eval()
  model.save(args.out)
  del train_set
  evaluate(model, load_episodes(args.test, args.device))
  print(f"[saved] {args.out}")


if __name__ == "__main__":
  main()
