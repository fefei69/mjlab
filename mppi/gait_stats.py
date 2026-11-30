"""Per-leg gait statistics of a jump policy running at a steady speed.

Runs many robots along the run-up at a fixed speed command, with no take-off,
and prints for each foot the share of time in contact, the swing height, the
mean load and the touch-downs per second, then every joint's mean and range. A
leg that never touches down, or one that carries far less load than its mirror
image, shows up at once.

  uv run python -m mppi.gait_stats --checkpoint logs/rsl_rl/.../model_9999.pt
"""

from __future__ import annotations

import argparse

import torch

from mjlab.sensor import ContactSensor
from mjlab.tasks.box_jump.mdp import JumpCommand
from mppi.run_box_jump import FEET, load_policy, make_env

# Measure between these times, s: after speeding up, before the edge.
WINDOW = (1.4, 2.6)


def main() -> None:
  p = argparse.ArgumentParser(description="Per-leg gait statistics.")
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--task", default="Mjlab-BoxJump-Unitree-Go1-Agile")
  p.add_argument("--speed", type=float, default=2.0, help="Run-up speed, m/s.")
  p.add_argument("--gravity", type=float, default=9.81)
  p.add_argument("--friction", type=float, default=1.0)
  p.add_argument("--num-envs", type=int, default=64)
  p.add_argument("--device", default="cuda:0")
  cli = p.parse_args()
  args = argparse.Namespace(
    task=cli.task,
    checkpoint=cli.checkpoint,
    num_envs=cli.num_envs,
    device=cli.device,
    gravity=(cli.gravity, cli.gravity),
    friction=(cli.friction, cli.friction),
    change_before=1.0,
    change_prob=0.0,
    constant_physics=True,
    video=False,
  )
  env = make_env(args)
  vec, policy = load_policy(env, args)
  cmd = env.command_manager.get_term("jump")
  assert isinstance(cmd, JumpCommand)
  robot = env.scene["robot"]
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor)
  sites = robot.find_sites(FEET, preserve_order=True)[0]
  n, dev, dt = env.num_envs, env.device, env.step_dt
  torch.manual_seed(0)
  vec.reset()
  obs = vec.get_observations()
  speed = torch.full((n,), cli.speed, device=dev)
  never = torch.full((n,), torch.inf, device=dev)
  vz = torch.ones(n, device=dev)
  contact, height, joints, load, vx = [], [], [], [], []
  for step in range(round(WINDOW[1] / dt)):
    cmd.set_plan(speed, never, vz)
    with torch.no_grad():
      obs, *_ = vec.step(policy(obs))
    if step * dt < WINDOW[0]:
      continue
    found, force = sensor.data.found, sensor.data.force
    assert found is not None and force is not None
    contact.append(found > 0)
    load.append(force[..., 2].abs())
    height.append(robot.data.site_pos_w[:, sites, 2].clone())
    joints.append(robot.data.joint_pos.clone())
    vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
  c = torch.stack(contact)  # (T, robots, feet)
  h = torch.stack(height)
  h = h - h.amin(0, keepdim=True)
  f = torch.stack(load)
  q = torch.stack(joints)
  seconds = len(c) * dt
  print(f"Speed {torch.stack(vx).mean():.2f} m/s (command {cli.speed}).")
  print("Foot  In contact  Swing height  Mean load  Touch-downs per s")
  for i, foot in enumerate(FEET):
    ci = c[..., i]
    swing = (h[..., i] * ~ci).amax(0).mean() * 100
    downs = (ci[1:] & ~ci[:-1]).float().sum(0).mean() / seconds
    print(
      f"{foot:4s}  {ci.float().mean():9.0%}  {swing:9.1f} cm"
      f"  {f[..., i].mean():7.1f} N  {downs:17.2f}"
    )
  print("Joint             Mean    Min    Max (rad; min and max averaged over robots)")
  for j, name in enumerate(robot.joint_names):
    print(
      f"{name:16s} {q[..., j].mean():+.2f}  {q[..., j].amin(0).mean():+.2f}"
      f"  {q[..., j].amax(0).mean():+.2f}"
    )
  env.close()


if __name__ == "__main__":
  main()
