"""Record one robot's run for offline rendering (`mppi/blender_scene.py`).

The recording is one `.npz` file: the robot's meshes and the course's boxes
once, the pose of every mesh at every policy step, and what the planner sampled
and chose at every re-plan. Positions are in the world frame, in metres.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv

VISUAL_GROUP = 2  # The geom group of the robot's visual meshes.
FEET = ("FR", "FL", "RR", "RL")  # Sites at the feet, in the order recorded.
TERRAIN_BODY = "terrain"  # The body that holds the course's boxes.


def foot_site_ids(env: ManagerBasedRlEnv) -> list[int]:
  """The indices, among the robot's sites, of its four feet."""
  return env.scene["robot"].find_sites(FEET, preserve_order=True)[0]


class SceneRecorder:
  """Collects one robot's run and writes it to a file."""

  def __init__(self, env: ManagerBasedRlEnv, robot_index: int, step_dt: float):
    model = env.sim.mj_model
    self.env, self.index = env, robot_index
    self.geoms = [
      g
      for g in range(model.ngeom)
      if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
      and model.geom_group[g] == VISUAL_GROUP
    ]
    boxes = [
      g
      for g in range(model.ngeom)
      if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
      and model.body(model.geom_bodyid[g]).name == TERRAIN_BODY
    ]
    data = env.sim.data
    self.static: dict[str, Any] = {
      "dt": step_dt,
      "geom_mesh": model.geom_dataid[self.geoms].copy(),
      "box_pos": data.geom_xpos[robot_index, boxes].cpu().numpy(),
      "box_mat": data.geom_xmat[robot_index, boxes].cpu().numpy(),
      "box_size": model.geom_size[boxes].copy(),
      "box_rgba": model.geom_rgba[boxes].copy(),
      "origin": env.scene.env_origins[robot_index].cpu().numpy(),
    }
    for m in range(model.nmesh):
      v0, nv = model.mesh_vertadr[m], model.mesh_vertnum[m]
      f0, nf = model.mesh_faceadr[m], model.mesh_facenum[m]
      self.static[f"mesh{m}_vert"] = model.mesh_vert[v0 : v0 + nv].copy()
      self.static[f"mesh{m}_face"] = model.mesh_face[f0 : f0 + nf].copy()
    self.static["num_meshes"] = model.nmesh
    self.feet = foot_site_ids(env)
    self.frames: dict[str, list[np.ndarray]] = {
      k: [] for k in ("geom_pos", "geom_mat", "trunk", "feet", "plan", "samples_on")
    }
    self.plans: dict[str, list[np.ndarray]] = {
      k: [] for k in ("samples", "costs", "path", "path_feet")
    }
    self.info: dict[str, list[float]] = {}

  def plan(
    self,
    samples: torch.Tensor,
    costs: torch.Tensor,
    path: torch.Tensor,
    path_feet: torch.Tensor,
  ) -> None:
    """A re-plan: the sampled trunk paths (K, H, 3) and their costs (K), and
    the trunk path (H, 3) and foot paths (H, 4, 3) of the plan chosen, all
    relative to the robot's spawn point."""
    origin = self.env.scene.env_origins[self.index]
    self.plans["samples"].append((samples + origin).cpu().numpy())
    self.plans["costs"].append(costs.cpu().numpy())
    self.plans["path"].append((path + origin).cpu().numpy())
    self.plans["path_feet"].append((path_feet + origin).cpu().numpy())

  def frame(self, samples_on: bool, **info: float) -> None:
    """The scene after a policy step. `samples_on` says whether the last
    re-plan's samples still stand; `info` is any numbers to keep per frame."""
    data, robot = self.env.sim.data, self.env.scene["robot"]
    i = self.index
    self.frames["geom_pos"].append(data.geom_xpos[i, self.geoms].cpu().numpy())
    self.frames["geom_mat"].append(data.geom_xmat[i, self.geoms].cpu().numpy())
    self.frames["trunk"].append(robot.data.root_link_pos_w[i].cpu().numpy())
    self.frames["feet"].append(robot.data.site_pos_w[i, self.feet].cpu().numpy())
    self.frames["plan"].append(np.array(len(self.plans["path"]) - 1))
    self.frames["samples_on"].append(np.array(samples_on))
    for key, value in info.items():
      self.info.setdefault(key, []).append(float(value))

  def save(self, path: Path, **meta: Any) -> None:
    out = dict(self.static)
    out.update({k: np.stack(v).astype(np.float32) for k, v in self.frames.items()})
    out["plan"] = out["plan"].astype(np.int32)
    out["samples_on"] = out["samples_on"].astype(bool)
    out.update({f"plan_{k}": np.stack(v) for k, v in self.plans.items() if v})
    out.update({f"info_{k}": np.array(v, np.float32) for k, v in self.info.items()})
    out.update({f"meta_{k}": np.array(v) for k, v in meta.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(f"[scene] {len(self.frames['trunk'])} frames -> {path}", flush=True)
