"""Render a recorded run (`mppi/scene_export.py`) in Blender, with Cycles.

Runs inside Blender's own Python, not the project's:

  blender -b --factory-startup -P mppi/blender_scene.py -- \
    --data run.npz --out frames/

The look is a dark studio: a white robot on dark boxes over a glossy floor, lit
by one spot that follows the robot. What the planner did is drawn as tubes: the
sampled rollouts from white (high cost) to orange (low cost), the plan being
followed in green (the trunk's path and the four feet's), and the path driven
in white. One PNG per frame; encode them with ffmpeg.

With `--ghosts` it renders one still instead (`still.png`): the robot at each of
those frames, the path driven up to the last, from a camera that does not move,
and prints where the robots and the boxes fall in the picture, for labels.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy  # type: ignore  # Blender's own module.
import numpy as np
from bpy_extras.object_utils import world_to_camera_view  # type: ignore
from mathutils import Matrix, Vector  # type: ignore

WHITE = (0.80, 0.80, 0.82)
ORANGE = (0.80, 0.16, 0.0)
GREEN = (0.0, 0.45, 0.22)
BOX = (0.07, 0.07, 0.08)
FLOOR = (0.035, 0.035, 0.04)
COST_BINS = 6  # Materials of the sampled rollouts, low cost first.


def material(
  name: str,
  color: tuple[float, float, float],
  roughness: float = 0.5,
  metallic: float = 0.0,
  emission: float = 0.0,
  coat: float = 0.0,
):
  mat = bpy.data.materials.new(name)
  mat.use_nodes = True
  bsdf = mat.node_tree.nodes["Principled BSDF"]
  bsdf.inputs["Base Color"].default_value = (*color, 1.0)
  bsdf.inputs["Roughness"].default_value = roughness
  bsdf.inputs["Metallic"].default_value = metallic
  bsdf.inputs["Coat Weight"].default_value = coat
  bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
  bsdf.inputs["Emission Strength"].default_value = emission
  return mat


def add(obj) -> None:
  bpy.context.scene.collection.objects.link(obj)


def box(name: str, pos, mat3, half, mat, bevel: float = 0.0):
  bpy.ops.mesh.primitive_cube_add(size=2.0)
  obj = bpy.context.active_object
  obj.name = name
  obj.data.materials.append(mat)
  world = Matrix.Translation(Vector(pos)) @ Matrix(mat3.tolist()).to_4x4()
  # The size goes into the mesh, so that the bevel is the same on every side.
  obj.data.transform(Matrix.Diagonal((*half, 1.0)))
  obj.matrix_world = world
  if bevel > 0:
    mod = obj.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments = bevel, 3
    for poly in obj.data.polygons:
      poly.use_smooth = True
  return obj


def tube(name: str, materials: list, resolution: int = 3):
  """A curve object whose splines are drawn as tubes; a point's radius is in
  millimetres."""
  curve = bpy.data.curves.new(name, "CURVE")
  curve.dimensions = "3D"
  curve.bevel_depth = 0.001
  curve.bevel_resolution = resolution
  curve.use_fill_caps = True
  for mat in materials:
    curve.materials.append(mat)
  obj = bpy.data.objects.new(name, curve)
  add(obj)
  return obj


def set_tubes(obj, lines, radii, slots=None) -> None:
  """Replace the tubes of `obj` by polylines `lines`, each (P, 3), with one
  radius (mm) and one material slot per line."""
  curve = obj.data
  curve.splines.clear()
  for i, pts in enumerate(lines):
    if len(pts) < 2:
      continue
    spline = curve.splines.new("POLY")
    spline.points.add(len(pts) - 1)
    co = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    spline.points.foreach_set("co", co.ravel())
    spline.points.foreach_set("radius", np.full(len(pts), float(radii[i])))
    if slots is not None:
      spline.material_index = int(slots[i])
  curve.update_tag()


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
  """`x` over time, low-passed with a Gaussian of `sigma` frames."""
  half = int(3 * sigma)
  kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
  padded = np.concatenate([np.full(half, x[0]), x, np.full(half, x[-1])])
  return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def setup_render(args) -> None:
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  prefs = bpy.context.preferences.addons["cycles"].preferences
  prefs.compute_device_type = "OPTIX"
  prefs.get_devices()
  for device in prefs.devices:
    device.use = device.type == "OPTIX"
  scene.cycles.device = "GPU"
  scene.cycles.samples = args.samples
  scene.cycles.use_denoising = True
  scene.cycles.use_adaptive_sampling = True
  scene.cycles.max_bounces = 6
  scene.render.use_persistent_data = True
  scene.render.resolution_x, scene.render.resolution_y = args.res
  scene.render.resolution_percentage = 100
  scene.render.image_settings.file_format = "PNG"
  scene.view_settings.view_transform = "AgX"
  scene.view_settings.look = args.look
  world = bpy.data.worlds.new("world")
  world.use_nodes = True
  background = world.node_tree.nodes["Background"]
  background.inputs["Color"].default_value = (0.02, 0.02, 0.025, 1.0)
  background.inputs["Strength"].default_value = args.ambient
  scene.world = world


def look_at(obj, eye, target) -> None:
  direction = Vector(target) - Vector(eye)
  obj.location = eye
  obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main() -> None:
  p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
  p.add_argument("--data", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True, help="Directory of the frames.")
  p.add_argument("--frames", type=int, nargs="+", default=None, help="Which; all.")
  p.add_argument("--every", type=int, default=1, help="Render every n-th frame.")
  p.add_argument("--res", type=int, nargs=2, default=(1280, 720))
  p.add_argument("--samples", type=int, default=96, help="Cycles samples.")
  p.add_argument("--rollouts", type=int, default=96, help="Sampled rollouts drawn.")
  p.add_argument("--ambient", type=float, default=0.3)
  p.add_argument(
    "--color",
    type=float,
    nargs=3,
    default=ORANGE,
    help="Of the low-cost rollouts.",
  )
  p.add_argument(
    "--plan-color",
    type=float,
    nargs=3,
    default=GREEN,
    help="Of the plan followed.",
  )
  p.add_argument("--spot", type=float, default=5000.0, help="Spot power, W.")
  p.add_argument(
    "--sun",
    type=float,
    default=0.0,
    help="Strength of a sun over the whole course, W/m^2: the boxes ahead of"
    " the spot stay visible.",
  )
  p.add_argument("--lens", type=float, default=35.0)
  p.add_argument("--look", default="AgX - Punchy", help="Of AgX.")
  p.add_argument("--glow", type=float, default=0.5, help="The plan's emission.")
  p.add_argument(
    "--eye",
    type=float,
    nargs=3,
    default=(-1.3, -2.2, 1.25),
    help="Camera, relative to the robot along the course and to the course.",
  )
  p.add_argument("--target", type=float, nargs=3, default=(0.8, 0.15, 0.25))
  p.add_argument(
    "--landing-length",
    type=float,
    default=None,
    help="Draw the planner's goal on every landing box, from the box itself:"
    " this much of its near end, m, shrunk by --goal-margin. Without it the"
    " recorded goal is drawn, level.",
  )
  p.add_argument("--goal-margin", type=float, default=0.4)
  p.add_argument(
    "--ghosts",
    type=int,
    nargs="+",
    default=None,
    help="Render one still with the robot at each of these frames.",
  )
  p.add_argument(
    "--still-eye",
    type=float,
    nargs=3,
    default=(15.5, -7.0, 3.4),
    help="The still's camera: along the course from the start, across, up.",
  )
  p.add_argument("--still-target", type=float, nargs=3, default=(9.6, 0.3, 0.1))
  args = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])

  d = np.load(args.data)
  bpy.ops.wm.read_factory_settings(use_empty=True)
  setup_render(args)
  scene = bpy.context.scene

  # The course: a glossy floor, and every box that stands above it.
  floor = box(
    "floor", (0, 0, -0.5), np.eye(3), (60, 60, 0.5), material("floor", FLOOR, 0.16)
  )
  floor.visible_shadow = False
  box_mat = material("box", BOX, 0.45)
  raised = []
  for i, (pos, mat3, half) in enumerate(
    zip(d["box_pos"], d["box_mat"], d["box_size"], strict=True)
  ):
    if pos[2] + half[2] > 0.01:
      box(f"box{i}", pos, mat3, half, box_mat, bevel=0.012)
      raised.append((pos, np.asarray(mat3).reshape(3, 3), half))
  raised.sort(key=lambda b: float(b[0][0]))  # The run-up box, then the others.
  # The region the planner aims for, as a thin bright frame on the landing box.
  top = float(d["origin"][2])
  goal = tube("goal", [material("goal", WHITE, 0.4, emission=0.8)])
  corners = [0, 1, 2, 3, 0, 1]
  if args.landing_length is None:
    x0, x1, y0, y1 = d["meta_goal"]
    frame = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])[corners]
    frames_of_goal = [np.column_stack([frame, np.full(len(frame), top + 0.004)])]
  else:
    # On each landing box's own top, tilted with it.
    m = args.goal_margin
    frames_of_goal = []
    for pos, rot, half in raised[1:]:
      x0, x1 = -half[0] + m, -half[0] + args.landing_length - m
      y0, y1 = -half[1] + m, half[1] - m
      z = half[2] + 0.004
      local = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])[corners]
      frames_of_goal.append(pos + local @ rot.T)
  set_tubes(goal, frames_of_goal, [4.0] * len(frames_of_goal))

  # The robot: one object per visual mesh.
  robot_mat = material("robot", WHITE, 0.32, metallic=0.15, coat=0.4)
  meshes = []
  for m in range(int(d["num_meshes"])):
    mesh = bpy.data.meshes.new(f"mesh{m}")
    mesh.from_pydata(d[f"mesh{m}_vert"].tolist(), [], d[f"mesh{m}_face"].tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.set_sharp_from_angle(angle=math.radians(40))
    mesh.materials.append(robot_mat)
    meshes.append(mesh)
  parts = []
  for g, m in enumerate(d["geom_mesh"]):
    obj = bpy.data.objects.new(f"part{g}", meshes[int(m)])
    add(obj)
    parts.append(obj)

  # The planner's tubes.
  ramp = np.linspace(0.0, 1.0, COST_BINS)[:, None]
  colors = (1 - ramp) * np.array(args.color) + ramp * np.array(WHITE)
  rollouts = tube(
    "rollouts",
    [
      material(f"rollout{i}", tuple(c), 0.5, emission=0.15 * (1 - r))
      for i, (c, r) in enumerate(zip(colors, ramp[:, 0], strict=True))
    ],
    resolution=1,
  )
  plan_mat = material("plan", tuple(args.plan_color), 0.4, emission=args.glow)
  plan = tube("plan", [plan_mat])
  trail = tube("trail", [material("trail", WHITE, 0.4, emission=0.3)])

  spot_data = bpy.data.lights.new("spot", "SPOT")
  spot_data.energy = args.spot
  spot_data.spot_size, spot_data.spot_blend = math.radians(95), 1.0
  spot_data.shadow_soft_size = 0.35
  spot = bpy.data.objects.new("spot", spot_data)
  add(spot)
  if args.sun > 0:
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy, sun_data.angle = args.sun, math.radians(8)
    sun = bpy.data.objects.new("sun", sun_data)
    add(sun)
    look_at(sun, (-2.0, -3.0, 6.0), (0.0, 0.0, 0.0))
  cam_data = bpy.data.cameras.new("camera")
  cam_data.lens = args.lens
  camera = bpy.data.objects.new("camera", cam_data)
  add(camera)
  scene.camera = camera

  trunk = d["trunk"]
  if args.ghosts:
    # One still: the robot at every one of these frames, a spot over each.
    origin = np.asarray(d["origin"], float)
    for f in args.ghosts:
      for g, m in enumerate(d["geom_mesh"]):
        obj = bpy.data.objects.new(f"ghost{f}_{g}", meshes[int(m)])
        add(obj)
        obj.matrix_world = (
          Matrix.Translation(Vector(d["geom_pos"][f][g].tolist()))
          @ Matrix(d["geom_mat"][f][g].tolist()).to_4x4()
        )
      light = bpy.data.objects.new(f"spot{f}", spot_data)
      add(light)
      x = float(trunk[f, 0])
      look_at(light, (x + 0.6, origin[1] - 1.2, top + 5.0), (x + 0.9, origin[1], top))
    for obj in (*parts, spot):
      obj.hide_render = True
    set_tubes(trail, [trunk[: max(args.ghosts) + 1]], [6.0])
    look_at(camera, origin + args.still_eye, origin + args.still_target)
    bpy.context.view_layer.update()
    points = {f"robot at frame {f}": trunk[f] for f in args.ghosts}
    for i, (pos, rot, half) in enumerate(raised):
      points[f"box {i}, middle of its top"] = pos + rot @ [0, 0, half[2]]
      points[f"box {i}, near end of its top"] = pos + rot @ [-half[0], 0, half[2]]
    for label, point in points.items():
      u, v, _ = world_to_camera_view(scene, camera, Vector(np.asarray(point).tolist()))
      print(f"[still] {label:32s} {u:.3f} {v:.3f}")
    args.out.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.out / "still.png")
    bpy.ops.render.render(write_still=True)
    return
  along = smooth(trunk[:, 0], sigma=12.0)  # What the camera and the spot follow.
  frames = args.frames or range(0, len(trunk), args.every)
  args.out.mkdir(parents=True, exist_ok=True)
  shown_plan = None
  for f in frames:
    for obj, pos, mat3 in zip(parts, d["geom_pos"][f], d["geom_mat"][f], strict=True):
      obj.matrix_world = (
        Matrix.Translation(Vector(pos.tolist())) @ Matrix(mat3.tolist()).to_4x4()
      )
    index = int(d["plan"][f])
    state = (index, bool(d["samples_on"][f]))
    if state != shown_plan:
      shown_plan = state
      lines, radii, slots = [], [], []
      if state[1] and index >= 0:
        costs = d["plan_costs"][index]
        order = np.argsort(costs)
        keep = order[np.linspace(0, len(order) - 1, args.rollouts).astype(int)]
        for rank, k in enumerate(keep[::-1]):  # High cost first.
          r = 1.0 - rank / max(len(keep) - 1, 1)  # 1 is the highest cost.
          lines.append(d["plan_samples"][index, k])
          radii.append(3.0 - 1.8 * r)
          slots.append(min(int(r * COST_BINS), COST_BINS - 1))
      set_tubes(rollouts, lines, radii, slots)
      lines, radii = [], []
      if index >= 0:
        lines = [d["plan_path"][index]]
        radii = [7.0]
        for foot in range(4):
          lines.append(d["plan_path_feet"][index, :, foot])
          radii.append(3.5)
      set_tubes(plan, lines, radii)
    set_tubes(trail, [trunk[: f + 1]], [4.0])

    x = float(along[f])
    eye = (x + args.eye[0], args.eye[1], top + args.eye[2])
    look_at(camera, eye, (x + args.target[0], args.target[1], top + args.target[2]))
    look_at(spot, (x + 0.6, -1.2, top + 5.0), (x + 0.9, 0.2, top))
    scene.render.filepath = str(args.out / f"{f:04d}.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
  main()
