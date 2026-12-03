"""Phase 2 of rapid motor adaptation for the jump policy: the adaptation module.

The teacher of phase 1 (`mjlab.tasks.box_jump.rma`) acts on a latent encoded
from the true values of what the task randomizes. Here the robots are driven by
the actor that is deployed, whose latent is estimated from the last half second
of what the robot sensed and did, and that estimate is regressed on the
teacher's latent at the same step. Only the adaptation module is trained.

  uv run python -m mppi.train_jump_adaptation --checkpoint <teacher model.pt>

The result, by default `student.pt` next to the teacher's checkpoint, is a
checkpoint of the task `Mjlab-BoxJump-Unitree-Go1-Agile-Rma`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from rsl_rl.models import MLPModel

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.box_jump.rma import HISTORY_GROUP, RmaStudent
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK_ID = "Mjlab-BoxJump-Unitree-Go1-Agile-Rma"
ON_PAD = "Metrics/jump/on_pad"


def act(actor: RmaStudent, obs, latent: torch.Tensor) -> torch.Tensor:
  """The base policy's action for a given latent."""
  state = MLPModel.get_latent(actor, obs)
  out = actor.mlp(torch.cat([state, latent], dim=-1))
  assert actor.distribution is not None
  return actor.distribution.deterministic_output(out)


def rollout(
  vec: RslRlVecEnvWrapper,
  actor: RmaStudent,
  steps: int,
  teacher: bool,
  keep: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
  """Drive the robots with the teacher's or the student's latent. Returns the
  histories and the teacher's latents of every step (empty unless `keep`), and
  how many episodes ended on the landing box, of how many that ended."""
  obs = vec.get_observations()
  histories, targets = [], []
  on_pad, ended = 0.0, 0
  with torch.no_grad():
    for _ in range(steps):
      target = actor.encode(obs)
      if keep:
        histories.append(obs[HISTORY_GROUP])
        targets.append(target)
      action = act(actor, obs, target if teacher else actor.adapt(obs))
      obs, _, dones, extras = vec.step(action)
      n = int(dones.sum())
      if n and ON_PAD in extras["log"]:
        on_pad += float(extras["log"][ON_PAD]) * n
        ended += n
  empty = torch.empty(0, device=vec.device)
  return (
    torch.cat(histories) if keep else empty,
    torch.cat(targets) if keep else empty,
    on_pad,
    ended,
  )


def main() -> None:
  p = argparse.ArgumentParser(description="Train the jump policy's adaptation module.")
  p.add_argument("--checkpoint", type=Path, required=True, help="Phase 1's.")
  p.add_argument("--out", type=Path, default=None)
  p.add_argument("--task", default=TASK_ID)
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--iterations", type=int, default=1500)
  p.add_argument("--steps", type=int, default=24, help="Policy steps per iteration.")
  p.add_argument("--epochs", type=int, default=2)
  p.add_argument("--batches", type=int, default=4)
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument(
    "--compare-steps",
    type=int,
    default=900,
    help="Steps the teacher, then the student, drive the robots at the end.",
  )
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  out = args.out or args.checkpoint.with_name("student.pt")
  torch.manual_seed(args.seed)

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  # Courses of every difficulty from the start: a checkpoint does not hold the
  # curriculum's levels, and the curriculum goes on from here.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.max_init_terrain_level = None
  env = ManagerBasedRlEnv(cfg, device=args.device)
  agent_cfg = load_rl_cfg(args.task)
  vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(vec, asdict(agent_cfg), device=args.device)
  infos = runner.load(
    str(args.checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location=args.device,
  )
  actor = runner.alg.get_policy()
  assert isinstance(actor, RmaStudent), type(actor)
  # The normalizers stay as phase 1 left them; only the module's weights move.
  actor.eval()
  actor.requires_grad_(False)
  actor.adaptation.requires_grad_(True)
  optimizer = torch.optim.Adam(actor.adaptation.parameters(), lr=args.lr)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, args.iterations, eta_min=args.lr / 20
  )

  vec.reset()
  on_pad, ended = 0.0, 0
  unexplained = torch.zeros(0)  # Of each latent, at the last report.
  for iteration in range(args.iterations):
    history, target, ok, n = rollout(vec, actor, args.steps, teacher=False)
    on_pad, ended = on_pad + ok, ended + n
    history = actor.history_normalizer(history)
    for _ in range(args.epochs):
      order = torch.randperm(len(history), device=history.device)
      for idx in order.chunk(args.batches):
        loss = (actor.adaptation(history[idx]) - target[idx]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()
    if iteration % 50 == 0 or iteration == args.iterations - 1:
      with torch.no_grad():
        error = (actor.adaptation(history) - target).square().mean(0)
        unexplained = error / target.var(0).clamp(min=1e-8)
      print(
        f"[adapt] iteration {iteration:5d}  error {error.mean().item():.4f}"
        f"  unexplained variance {unexplained.mean().item():6.1%}"
        f"  on the box {on_pad / max(ended, 1):6.1%} of {ended} episodes",
        flush=True,
      )
      on_pad, ended = 0.0, 0

  out.parent.mkdir(parents=True, exist_ok=True)
  infos = {**(infos or {}), "teacher": str(args.checkpoint)}
  torch.save(
    {
      "actor_state_dict": actor.state_dict(),
      "iter": args.iterations,
      "infos": infos,
    },
    out,
  )
  print(f"[saved] {out}", flush=True)
  print(
    "[adapt] unexplained variance of each latent: "
    + " ".join(f"{u:.0%}" for u in unexplained.tolist())
  )
  rates = {}
  for teacher in (True, False):
    vec.reset()
    _, _, ok, n = rollout(vec, actor, args.compare_steps, teacher, keep=False)
    rates[teacher] = ok / max(n, 1)
  print(
    f"[adapt] episodes ended on the box: teacher {rates[True]:.1%},"
    f" student {rates[False]:.1%}"
  )
  env.close()


if __name__ == "__main__":
  main()
