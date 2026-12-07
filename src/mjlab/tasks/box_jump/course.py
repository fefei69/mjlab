"""The box-jump course: a long box to build up speed, a gap, a smaller box.

Both boxes stand on flat ground with their tops at the same height. The robot
spawns near the back of the long box, facing the gap along +x. Missing the small
box, short or long, drops the robot to the ground.

The course can go on: further landing boxes, each reached by a jump off the one
before it, which is then the run-up. Any landing box can be tilted.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import make_plane
from mjlab.utils import spec_config as spec_cfg

_SKY = spec_cfg.TextureCfg(
  name="sky",
  type="skybox",
  builtin="gradient",
  rgb1=(0.55, 0.66, 0.80),
  rgb2=(0.10, 0.12, 0.16),
  width=512,
  height=3072,
)
_RUNUP_COLOR = (0.36, 0.48, 0.66, 1.0)
_PAD_COLOR = (0.93, 0.58, 0.20, 1.0)


_LEVEL = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _tilt(roll: float, pitch: float) -> tuple[tuple[float, ...], ...]:
  """Rotation of a box tilted by `roll` about the course's axis and by `pitch`
  about the sideways axis, degrees."""
  r, p = np.radians(roll), np.radians(pitch)
  about_x = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
  about_y = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
  return tuple(tuple(float(v) for v in row) for row in about_y @ about_x)


@dataclass(frozen=True)
class PadLayout:
  """A landing box, in metres along +x from the spawn point."""

  start: float
  end: float
  y: float
  """Sideways offset of the box's centre from the run-up's centre line."""
  half_width: float
  land_end: float
  """End of the stretch to land and stop in, which starts at `start`: the whole
  box, or its near part when the rest is the run-up to the next box."""
  tilt: tuple[tuple[float, ...], ...] = _LEVEL
  """Rotation of the box about the centre of its top; identity: level."""

  def top(self, dx, dy):
    """Height of the box's top, relative to the level top, at (dx, dy) from its
    centre; works on floats, arrays and tensors."""
    nx, ny, nz = (row[2] for row in self.tilt)
    return -(nx * dx + ny * dy) / nz


@dataclass(frozen=True)
class CourseLayout:
  """Where the course's parts are, in metres along +x from the spawn point."""

  edge: float
  """Front edge of the long box, where the gap starts."""
  runup_half_width: float
  height: float
  """Height of the box tops above the ground (of a tilted one: of its centre)."""
  pads: tuple[PadLayout, ...]
  """The landing boxes in the order they are jumped onto."""

  # The first landing box, the only one of a course with one jump.

  @property
  def pad_start(self) -> float:
    return self.pads[0].start

  @property
  def pad_end(self) -> float:
    return self.pads[0].end

  @property
  def pad_half_width(self) -> float:
    return self.pads[0].half_width

  @property
  def pad_y(self) -> float:
    return self.pads[0].y

  @property
  def pad_tilt(self) -> tuple[tuple[float, ...], ...]:
    return self.pads[0].tilt

  def pad_top(self, dx, dy):
    """`PadLayout.top` of the first landing box."""
    return self.pads[0].top(dx, dy)


@dataclass(frozen=True)
class NextPadCfg:
  """A further landing box, reached by a jump off the box before it."""

  gap: float = 0.5
  length: float = 1.0
  offset_y: float = 0.0
  """Sideways offset from the run-up's centre line, m."""
  roll: float = 0.0
  pitch: float = 0.0
  """Tilt, degrees, as `BoxJumpCourseCfg.pad_roll` and `pad_pitch`."""


@dataclass(kw_only=True)
class BoxJumpCourseCfg(SubTerrainCfg):
  """One course per terrain tile. Ranges go from difficulty 0 to difficulty 1."""

  height: float = 0.4
  runup_length: float = 6.0
  runup_width: float = 1.0
  gap_range: tuple[float, float] = (0.5, 0.5)
  pad_length_range: tuple[float, float] = (1.0, 1.0)
  pad_width: float = 1.0
  pad_offset_y: float = 0.0
  """Sideways offset of the landing box from the run-up's centre line, m."""
  pad_roll: float = 0.0
  """Tilt of the landing box about the course's axis, degrees. Positive raises
  its +y side: a box offset to +y then slopes down toward the centre line."""
  pad_pitch: float = 0.0
  """Tilt of the landing box about the sideways axis, degrees. Positive lowers
  its far end: downhill along the course."""
  next_pads: tuple[NextPadCfg, ...] = ()
  """Further landing boxes, as wide as the first, each jumped onto from the box
  before it."""
  landing_length: float | None = None
  """How much of each landing box, from its near end, is for landing and
  stopping: what the policy and a planner are told of the box. The rest is the
  run-up to the next box. None: all of it."""
  start_offset: float = 0.5
  """Spawn point's distance from the back end of the long box."""
  margin: float = 1.0
  """Ground before the long box and after the small box."""

  def tile_size(self) -> tuple[float, float]:
    """The smallest tile that holds the course at every difficulty."""
    length = (
      2 * self.margin
      + self.runup_length
      + max(self.gap_range)
      + max(self.pad_length_range)
      + sum(pad.gap + pad.length for pad in self.next_pads)
    )
    offset = max(
      abs(y) for y in (self.pad_offset_y, *(p.offset_y for p in self.next_pads))
    )
    width = max(self.runup_width, self.pad_width + 2 * offset)
    width += 2 * self.margin
    return (length, width)

  def layout(self, difficulty: float) -> CourseLayout:
    gap = float(np.interp(difficulty, (0.0, 1.0), self.gap_range))
    pad_length = float(np.interp(difficulty, (0.0, 1.0), self.pad_length_range))
    edge = self.runup_length - self.start_offset

    def pad(start: float, length: float, y: float, roll: float, pitch: float):
      land = length if self.landing_length is None else self.landing_length
      return PadLayout(
        start=start,
        end=start + length,
        y=y,
        half_width=self.pad_width / 2,
        land_end=start + min(land, length),
        tilt=_tilt(roll, pitch),
      )

    pads = [
      pad(edge + gap, pad_length, self.pad_offset_y, self.pad_roll, self.pad_pitch)
    ]
    for more in self.next_pads:
      start = pads[-1].end + more.gap
      pads.append(pad(start, more.length, more.offset_y, more.roll, more.pitch))
    return CourseLayout(
      edge=edge,
      runup_half_width=self.runup_width / 2,
      height=self.height,
      pads=tuple(pads),
    )

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng  # The layout is set by the difficulty alone.
    body = spec.body("terrain")
    layout = self.layout(difficulty)
    spawn = np.array([self.margin + self.start_offset, self.size[1] / 2, self.height])

    def box(
      start: float, end: float, half_width: float, y: float = 0.0
    ) -> mujoco.MjsGeom:
      """A box from the ground up to the course height, x and y from spawn."""
      return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=((end - start) / 2, half_width, self.height / 2),
        pos=(spawn[0] + (start + end) / 2, spawn[1] + y, self.height / 2),
      )

    ground = make_plane(body, self.size, 0.0, center_zero=False)[0]
    ground.material = _floor_material(spec)  # A checker, so speed is visible.
    runup = box(-self.start_offset, layout.edge, layout.runup_half_width)

    def landing_box(pad: PadLayout) -> mujoco.MjsGeom:
      if pad.tilt == _LEVEL:
        return box(pad.start, pad.end, pad.half_width, pad.y)
      # Turned about the centre of its top, and deeper, so that the raised side
      # leaves no opening under the box.
      tilt = np.array(pad.tilt)
      half_height = self.height / 2 + 0.3
      top = np.array(
        [spawn[0] + (pad.start + pad.end) / 2, spawn[1] + pad.y, self.height]
      )
      quat = np.zeros(4)
      mujoco.mju_mat2Quat(quat, tilt.ravel())
      return body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=((pad.end - pad.start) / 2, pad.half_width, half_height),
        pos=tuple(top - tilt @ np.array([0.0, 0.0, half_height])),
        quat=tuple(quat),
      )

    geometries = [
      TerrainGeometry(geom=ground),
      TerrainGeometry(geom=runup, color=_RUNUP_COLOR),
      *(
        TerrainGeometry(geom=landing_box(pad), color=_PAD_COLOR) for pad in layout.pads
      ),
    ]
    return TerrainOutput(origin=spawn, geometries=geometries)


def _floor_material(spec: mujoco.MjSpec) -> str:
  """The checker floor's material, added to `spec` the first time."""
  name = "box_jump_floor"
  if spec.material(name) is None:
    spec.add_texture(
      name=name,
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=(0.2, 0.3, 0.4),
      rgb2=(0.1, 0.2, 0.3),
      markrgb=(0.8, 0.8, 0.8),
      width=300,
      height=300,
    )
    material = spec.add_material(
      name=name, texuniform=True, texrepeat=(4.0, 4.0), reflectance=0.2
    )
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
  return name


def box_jump_terrain(course: BoxJumpCourseCfg, num_rows: int = 1) -> TerrainEntityCfg:
  """A terrain of `num_rows` courses; row r has difficulty r / (num_rows - 1)."""
  generator = TerrainGeneratorCfg(
    size=course.tile_size(),
    num_rows=num_rows,
    num_cols=1,
    curriculum=True,
    sub_terrains={"box_jump": course},
    border_width=10.0,
  )
  cfg = TerrainEntityCfg(terrain_type="generator", terrain_generator=generator)
  cfg.textures = (*cfg.textures, _SKY)
  return cfg


# The demo (cpw, 2026-11-24): about 5.5 m of run-up to reach 2 to 3 m/s, a gap
# near Go1's body length (0.65 m), and a landing box short enough that a 20 to 40%
# error in jump length misses it. Gravity and foot friction change 2.5 m before
# the edge, about 1 s before take-off at 2.5 m/s.
DEMO_COURSE = BoxJumpCourseCfg()
DEMO_GRAVITY_RANGE = (7.0, 12.0)
"""Gravity after the change, in m/s^2. Nominal is 9.81."""
DEMO_FRICTION_RANGE = (0.4, 1.0)
"""Foot friction after the change. Nominal is 1.0; training saw 0.3 to 1.5."""
DEMO_CHANGE_BEFORE_EDGE = 2.5
"""Distance before the edge at which gravity and friction change, in metres."""
