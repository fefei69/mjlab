"""Render the report's picture of the task: the robot at a few instants.

One robot runs the course at nominal gravity and friction under the MPPI
planner; with `--next-pad` the course has further landing boxes, jumped in a
row. Its state is recorded at every step, then a fixed camera renders the
empty course and the robot at a few instants, and those are laid over each
other. The floor beyond the course and the sky are made white for print.

It also prints where points of the course fall in the image, as fractions from
the lower left corner: the coordinates of the labels in scene_figure.tex.

  MUJOCO_GL=egl PYTHONPATH=. uv run python notes/report2/render_scene.py \
    --out notes/report2/scene.jpg

The picture of the second report, three tilted boxes in a row:

  MUJOCO_GL=egl PYTHONPATH=. uv run python notes/report2/render_scene.py \
    --out notes/report2/scene_seq.jpg --pad-length 2.5 --pad-roll 20 \
    --next-pad 0.5 2.5 0.0 -20 --next-pad 0.5 2.5 0.5 20 --landing-length 1.0 \
    --pause 0 --start-vz 2.0 --goal-margin 0.4 --w-terminal 20 --duration 8 \
    --runup-at 4.3 --lookat 9.9 0.25 0.0 --distance 10.8 --azimuth 112 \
    --elevation -20 --size 3200 1100 --crop 0.0 0.2 1.0 0.755
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from mppi.jump_planner import NOMINAL_GRAVITY
from mppi.run_box_jump import load_policy, make_env
from mppi.sim_mppi import SimMppi, SimMppiCfg
from mppi.viz import draw_polyline
from PIL import Image, ImageFilter
from scipy.ndimage import binary_closing, binary_fill_holes

from mjlab.tasks.box_jump.mdp import JumpCommand, JumpPhase
from mjlab.viewer import ViewerConfig
from mjlab.viewer.debug_visualizer import DebugVisualizer

TASK_ID = "Mjlab-BoxJump-Unitree-Go1-Agile"
CHECKPOINT = Path(
  "logs/rsl_rl/go1_box_jump_agile/2026-11-29_18-02-31_var10/model_9999.pt"
)
PATH_COLOR = (1.0, 0.55, 0.1, 0.9)
# Points of the course to locate in the image: forward from the start, sideways
# from the run-up's centre line, and up from the boxes' tops, in metres.
COURSE_POINTS = {
  "run-up edge, middle": (5.5, 0.0, 0.0),
  "landing box, near front corner": (6.0, 0.0, 0.0),
  "landing box, near back corner": (7.0, 0.0, 0.0),
  "landing box, front middle": (6.0, 0.5, 0.0),
  "run-up, near top edge at 3 m": (3.0, -0.5, 0.0),
  "run-up, near top edge at 4 m": (4.0, -0.5, 0.0),
  "run-up, near face": (3.3, -0.5, -0.2),
  "landing box, near face": (6.5, 0.0, -0.2),
  "gap, at the boxes' tops": (5.75, 0.0, 0.0),
}


def run_jump(env, args: argparse.Namespace) -> dict[str, torch.Tensor]:
  """One planned jump: the simulator's joint positions, the trunk's position
  on the course and the jump's phase at every policy step."""
  vec, policy = load_policy(env, args)
  cmd = env.command_manager.get_term("jump")
  assert isinstance(cmd, JumpCommand)
  cfg = SimMppiCfg(
    start_vz=args.start_vz, goal_margin=args.goal_margin, w_terminal=args.w_terminal
  )
  planner = SimMppi(args, 1, policy, cfg)
  gravity = torch.full((1,), NOMINAL_GRAVITY, device=env.device)
  friction = torch.ones(1, device=env.device)
  vec.reset()
  obs = vec.get_observations()
  qpos, pos, phase, plan_t = [], [], [], 0.0
  for step in range(round(args.duration / env.step_dt)):
    t = step * env.step_dt
    qpos.append(env.sim.data.qpos[:].clone().cpu())
    pos.append(cmd.position()[0].clone().cpu())
    phase.append(int(cmd.phase[0]))
    if step % 5 == 0 and bool((cmd.phase == JumpPhase.RUN).any()):
      planner.shift(t - plan_t)
      plan_t = t
      planner.plan(env, gravity, friction)
    vx, vy, wz, jump, vz = planner.command_at(planner.mean, t - plan_t)
    cmd.set_plan(vx, torch.where(jump, -torch.inf, torch.inf), vz, vy=vy, wz=wz)
    with torch.no_grad():
      obs, *_ = vec.step(policy(obs))
    # On a box that is not the last: on to the next jump, as in `mppi.sim_mppi`.
    rest_speed = 0.3 if args.pause > 0 else torch.inf
    onward = cmd.at_rest(after=args.pause, speed=rest_speed).nonzero().flatten()
    if len(onward) > 0:
      cmd.next_jump(onward)
      planner.restart(onward)
  planner.env.close()
  print(
    f"[scene] on the box at the end: {bool(cmd.success[0])},"
    f" box {int(cmd.stage[0]) + 1} of {cmd.num_jumps}"
  )
  return {
    "qpos": torch.stack(qpos),
    "pos": torch.stack(pos),
    "phase": torch.tensor(phase),
  }


def instants(run: dict[str, torch.Tensor], args: argparse.Namespace) -> list[int]:
  """The steps to show: along the run-up, in every flight, and at rest."""
  pos, phase = run["pos"].numpy(), run["phase"].numpy()
  keys = [int(np.argmax(pos[:, 0] >= x)) for x in args.runup_at]
  flying = np.flatnonzero(phase == int(JumpPhase.FLIGHT))
  # One flight per jump: runs of consecutive steps in flight.
  for flight in np.split(flying, np.flatnonzero(np.diff(flying) > 1) + 1):
    if len(flight):
      keys.append(int(flight[round(args.flight_frac * (len(flight) - 1))]))
  return [*keys, len(pos) - 1]


def main() -> None:
  p = argparse.ArgumentParser(description="Render the report's picture of the task.")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
  p.add_argument("--task", default=TASK_ID)
  p.add_argument("--size", type=int, nargs=2, default=(2400, 1300))
  p.add_argument(
    "--crop",
    type=float,
    nargs=4,
    default=(0.0, 0.17, 1.0, 0.99),
    help="Left, top, right, bottom of the part kept, as fractions.",
  )
  p.add_argument("--width", type=int, default=2000, help="Saved width, pixels.")
  p.add_argument(
    "--lookat", type=float, nargs=3, default=(5.0, 0.25, 0.25), help="On the course."
  )
  p.add_argument("--distance", type=float, default=5.2)
  p.add_argument("--azimuth", type=float, default=120.0)
  p.add_argument("--elevation", type=float, default=-24.0)
  p.add_argument("--fovy", type=float, default=30.0)
  p.add_argument("--sun", type=float, nargs=3, default=(0.25, 0.4, -1.0))
  p.add_argument(
    "--runup-at",
    type=float,
    nargs="*",
    default=[3.0, 4.3],
    help="Show the robot where it passes these distances on the run-up, m.",
  )
  p.add_argument(
    "--flight-frac", type=float, default=0.45, help="How far into the flight."
  )
  p.add_argument("--duration", type=float, default=5.0)
  p.add_argument("--gap", type=float, default=0.5)
  p.add_argument("--pad-offset", type=float, default=0.5)
  p.add_argument("--pad-length", type=float, default=None, help="Landing box, m.")
  p.add_argument("--pad-roll", type=float, default=0.0, help="Its tilt, degrees.")
  p.add_argument(
    "--next-pad",
    type=float,
    nargs=4,
    action="append",
    default=None,
    metavar=("GAP", "LENGTH", "OFFSET", "ROLL"),
    help="A further landing box, as in `mppi.sim_mppi`; repeatable.",
  )
  p.add_argument("--landing-length", type=float, default=None)
  p.add_argument("--pause", type=float, default=0.5, help="As in `mppi.sim_mppi`.")
  p.add_argument("--start-vz", type=float, default=SimMppiCfg.start_vz)
  p.add_argument("--goal-margin", type=float, default=SimMppiCfg.goal_margin)
  p.add_argument("--w-terminal", type=float, default=SimMppiCfg.w_terminal)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  args.num_envs = 1
  args.gravity, args.friction = (NOMINAL_GRAVITY,) * 2, (1.0, 1.0)
  args.constant_physics, args.change_before, args.change_prob = True, 1.0, 0.0
  args.nominal_com, args.trunk_mass, args.vz_range = True, None, (0.5, 2.5)
  args.video = True  # The environment renders.
  width, height = args.size
  args.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    width=width,
    height=height,
    fovy=args.fovy,
    max_extra_envs=0,
  )
  torch.manual_seed(args.seed)
  env = make_env(args)
  run = run_jump(env, args)
  pos = run["pos"].numpy()
  keys = instants(run, args)

  cmd = env.command_manager.get_term("jump")
  assert isinstance(cmd, JumpCommand)
  robot = env.scene["robot"]
  # The course's origin in the world: where its distances are measured from.
  origin = (robot.data.root_link_pos_w[0] - cmd.position()[0]).cpu().numpy()

  renderer = env._offline_renderer  # noqa: SLF001
  assert renderer is not None
  model, cam = renderer._model, renderer._cam  # noqa: SLF001
  cam.lookat[:] = origin + np.array(args.lookat)
  cam.distance, cam.azimuth, cam.elevation = (
    args.distance,
    args.azimuth,
    args.elevation,
  )
  scene = renderer.renderer.scene
  scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
  # The robot carries a light that follows it. One fixed sun instead, so that
  # every instant is lit alike and only the robot differs between renders.
  sun = np.array(args.sun) / np.linalg.norm(args.sun)
  model.light_bodyid[:] = 0
  model.light_mode[:] = int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED)
  model.light_type[:] = int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  model.light_pos[:] = origin + np.array([3.5, 0.0, 6.0])
  model.light_dir[:] = sun
  model.light_specular[:] = 0.05
  trunk = next(i for i in range(model.nbody) if "trunk" in model.body(i).name)
  robot_geoms = np.flatnonzero(
    model.body_rootid[model.geom_bodyid] == model.body_rootid[trunk]
  )

  # The trunk's path, stopped short of where the robot ends so that it does not
  # poke through it.
  path = origin + pos[: int(np.argmax(pos[:, 0] >= pos[-1, 0] - 0.2))]

  def draw(vis: DebugVisualizer) -> None:
    draw_polyline(vis, path, 0.012, PATH_COLOR)

  env.manager_visualizers["scene"] = type(
    "Overlay", (), {"debug_vis": staticmethod(draw)}
  )()

  def render(qpos: torch.Tensor) -> np.ndarray:
    env.sim.data.qpos[:] = qpos.to(env.device)
    env.sim.forward()
    return np.asarray(env.render()).astype(np.int16)

  def robot_pixels() -> np.ndarray:
    """Which pixels of the picture just rendered show the robot itself."""
    renderer.renderer.enable_segmentation_rendering()
    seg = renderer.renderer.render()
    renderer.renderer.disable_segmentation_rendering()
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    return is_geom & np.isin(seg[..., 0], robot_geoms)

  away = run["qpos"][0].clone()
  away[0, 0] += 60.0
  empty = render(away)
  out = empty.copy()
  covered = np.zeros(empty.shape[:2], dtype=np.float32)
  for key in keys:
    frame = render(run["qpos"][key])
    # The robot, and what it changes around it: its shadow.
    changed = np.abs(frame - empty).sum(-1) > 18
    solid = binary_fill_holes(binary_closing(robot_pixels() | changed, iterations=2))
    assert solid is not None
    mask = Image.fromarray((solid * 255).astype(np.uint8))
    mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    m = np.asarray(mask).astype(np.float32) / 255.0
    out = (m[..., None] * frame + (1 - m[..., None]) * out).astype(np.int16)
    covered = np.maximum(covered, m)

  # The floor beyond the course is flat grey and the sky blue-grey: white.
  r, g, b = (empty[..., i] for i in range(3))
  grey = (np.abs(r - g) < 6) & (np.abs(g - b) < 6)
  sky = (b - r > 10) & (b - r < 45) & (b < 140) & (np.abs(b - g) < 30)
  sky &= np.cumsum(~(grey | sky), axis=0) == 0  # Only from the top down.
  flat = Image.fromarray(((grey | sky) * 255).astype(np.uint8))
  flat = flat.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.7))
  f = (np.asarray(flat).astype(np.float32) / 255.0) * (1 - covered)
  out = (f[..., None] * 255 + (1 - f[..., None]) * out).astype(np.int16)

  left, right = round(args.crop[0] * width), round(args.crop[2] * width)
  top, bottom = round(args.crop[1] * height), round(args.crop[3] * height)
  picture = Image.fromarray(out.astype(np.uint8)).crop((left, top, right, bottom))
  scale = args.width / picture.width
  picture = picture.resize(
    (args.width, round(scale * picture.height)), Image.Resampling.LANCZOS
  )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  picture.convert("RGB").save(args.out, quality=92)
  print(f"[scene] {picture.width} x {picture.height} -> {args.out}")

  # Where points fall in the saved picture, from its lower left corner.
  az, el = np.radians(args.azimuth), np.radians(args.elevation)
  forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
  eye = np.array(cam.lookat) - args.distance * forward
  side = np.cross(forward, [0.0, 0.0, 1.0])
  side /= np.linalg.norm(side)
  up = np.cross(side, forward)
  focal = 0.5 * height / np.tan(np.radians(args.fovy) / 2)
  points: dict[str, tuple[float, ...]] = dict(COURSE_POINTS)
  for i, key in enumerate(keys):
    points[f"trunk at instant {i + 1}"] = tuple(float(v) for v in pos[key])
  for label, point in points.items():
    v = origin + np.array(point) - eye
    x = width / 2 + focal * (v @ side) / (v @ forward)
    y = height / 2 + focal * (v @ up) / (v @ forward)
    fx = (x - left) / (right - left)
    fy = (y - (height - bottom)) / (bottom - top)
    print(f"[scene] {label:32s} {fx:.3f} {fy:.3f}")
  env.close()


if __name__ == "__main__":
  main()
