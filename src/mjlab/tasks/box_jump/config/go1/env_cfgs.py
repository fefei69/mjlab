"""Unitree Go1 box-jump environment configurations.

Built on the Go1 rough-terrain velocity config for the robot, its contact
sensors and action scale, with the terrain, command, observations, rewards,
events, terminations and curriculum replaced.
"""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.box_jump import mdp as jump_mdp
from mjlab.tasks.box_jump.course import (
  DEMO_FRICTION_RANGE,
  DEMO_GRAVITY_RANGE,
  BoxJumpCourseCfg,
  box_jump_terrain,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_rough_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

FEET = tuple(f"{leg}_foot_collision" for leg in ("FR", "FL", "RR", "RL"))
# Training courses, easiest row first: the gap grows and the landing box
# shrinks. The demo course (gap 0.5 m, box 1.0 m) is two thirds of the way.
TRAIN_COURSE = BoxJumpCourseCfg(gap_range=(0.1, 0.7), pad_length_range=(2.0, 1.0))
TRAIN_ROWS = 10
# Actor history for the policy with memory: 25 policy steps, 0.5 s.
HISTORY_LENGTH = 25
# Gravity and foot friction: each episode starts somewhere in these ranges, and
# in half of them they change once on the run-up.
PHYSICS_PARAMS = {
  "asset_cfg": SceneEntityCfg("robot", geom_names=FEET),
  "start_gravity_range": DEMO_GRAVITY_RANGE,
  "start_friction_range": (DEMO_FRICTION_RANGE[0], 1.2),
  "gravity_range": DEMO_GRAVITY_RANGE,
  "friction_range": DEMO_FRICTION_RANGE,
  "onset_x": (0.5, 4.5),
  "prob": 0.5,
}
# The largest pull when the pull is randomized, N: above the 12 N of the
# evaluations, so those are inside the range and not at its edge.
PULL_MAX_FORCE = 15.0
# The robust variant (2026-11-25): changes come later and more often, a third of
# them low gravity with low friction, the case where a fast landing is hardest
# to stop from.
ROBUST_PHYSICS_PARAMS = {
  **PHYSICS_PARAMS,
  "start_friction_range": (0.35, 1.2),
  "friction_range": (0.35, 1.0),
  "onset_x": (2.0, 5.0),
  "prob": 0.6,
  "hard_prob": 0.3,
  "hard_gravity_range": (7.0, 8.5),
  "hard_friction_range": (0.35, 0.6),
}


def unitree_go1_box_jump_env_cfg(
  play: bool = False,
  history_length: int = 0,
  robust: bool = False,
  agile: bool = False,
  rma: bool = False,
  pull: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Go1 runs along the long box and jumps onto the small one on command.

  With `history_length` > 0 the actor sees that many past steps of every
  observation except the command and the course ahead. `rma` leaves the actor's
  observations as they are and adds the two groups that rapid motor adaptation
  (`rma.py`) needs: "env_factors", the true values of what is randomized, and
  "history", the last `HISTORY_LENGTH` steps of what the robot senses and does,
  as (steps, channels). `robust` adds a penalty
  on forward speed after landing, oversamples late, hard gravity and friction
  changes, and randomizes the robot more: trunk mass (a payload), PD gains,
  motor torque limits, and small pushes. Those extra randomization events are
  named "dr_*" so that evaluations can drop them. `pull` adds one more: a
  constant horizontal force on the trunk, drawn at each reset, which the critic
  and the "env_factors" group then see.
  """
  cfg = unitree_go1_rough_env_cfg()

  # Few contacts on two boxes: the flat-terrain solver budget is enough.
  cfg.sim.njmax = 300
  cfg.sim.nconmax = None
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.episode_length_s = 6.0

  cfg.scene.terrain = box_jump_terrain(TRAIN_COURSE, num_rows=TRAIN_ROWS)
  cfg.scene.terrain.max_init_terrain_level = 0
  # No ray casts: the course ahead comes from the command term.
  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan", "self_collision")
  )

  cfg.commands = {"jump": jump_mdp.JumpCommandCfg(course=TRAIN_COURSE)}

  # Observations.
  actor = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
      noise=Unoise(n_min=-0.3, n_max=0.3),
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
    ),
    # The accelerometer reads gravity plus the trunk's acceleration, in m/s^2.
    "accelerometer": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_acc"},
      noise=Unoise(n_min=-0.5, n_max=0.5),
      clip=(-50.0, 50.0),
      scale=0.1,
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"biased": True},
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "jump"}
    ),
    "course": ObservationTermCfg(
      func=jump_mdp.course_ahead, clip=(-2.0, 8.0), scale=0.25
    ),
  }
  critic = {
    **{k: replace(v, noise=None) for k, v in actor.items()},
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "physics": ObservationTermCfg(func=jump_mdp.physics_params),
    "base_height": ObservationTermCfg(func=jump_mdp.base_height),
    "phase": ObservationTermCfg(func=jump_mdp.jump_phase),
    "foot_contact": ObservationTermCfg(
      func=mdp.foot_contact, params={"sensor_name": "feet_ground_contact"}
    ),
  }
  if history_length > 0:
    for name, term in actor.items():
      if name not in ("command", "course"):
        actor[name] = replace(term, history_length=history_length)
  cfg.observations["actor"].terms = actor
  cfg.observations["critic"].terms = critic
  if rma:
    cfg.observations["env_factors"] = ObservationGroupCfg(
      terms={
        "physics": ObservationTermCfg(func=jump_mdp.physics_params),
        "robot": ObservationTermCfg(
          func=jump_mdp.robot_params,
          params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk",))},
        ),
      },
    )
    cfg.observations["history"] = ObservationGroupCfg(
      terms={
        name: replace(term, history_length=HISTORY_LENGTH, flatten_history_dim=False)
        for name, term in actor.items()
        if name not in ("command", "course")
      },
      enable_corruption=True,
    )

  # Events: start on the long box facing the gap; gravity and friction change.
  cfg.events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"y": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": cfg.events["reset_robot_joints"],
    "encoder_bias": cfg.events["encoder_bias"],
    "base_com": cfg.events["base_com"],
    "physics_change": EventTermCfg(
      func=jump_mdp.physics_change, mode="step", params=dict(PHYSICS_PARAMS)
    ),
  }

  # Rewards are scaled by the 0.02 s step, so one-off terms (lift-off, falling)
  # carry large weights: 300 at lift-off is worth up to 6, like 3 s of tracking.
  cfg.rewards = {
    "track_velocity": RewardTermCfg(
      func=jump_mdp.track_jump_velocity, weight=2.0, params={"std": 0.5}
    ),
    "track_yaw_rate": RewardTermCfg(
      func=jump_mdp.track_jump_yaw_rate, weight=0.5, params={"std": 0.5}
    ),
    "takeoff_velocity": RewardTermCfg(
      func=jump_mdp.takeoff_velocity,
      weight=300.0,
      params={"std_vz": 0.5, "std_vx": 0.6},
    ),
    "takeoff_push": RewardTermCfg(func=jump_mdp.takeoff_push, weight=5.0),
    "landed_on_pad": RewardTermCfg(func=jump_mdp.landed_on_pad, weight=2.0),
    "flat_orientation": RewardTermCfg(func=mdp.flat_orientation_l2, weight=-1.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-2.0),
    "torques": RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-5),
    "thigh_collision": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "thigh_ground_touch"},
    ),
    "shank_collision": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "shank_ground_touch"},
    ),
    "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-200.0),
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_off": TerminationTermCfg(func=jump_mdp.fell_off_course),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(80.0)}
    ),
    "trunk_contact": TerminationTermCfg(
      func=mdp.illegal_contact, params={"sensor_name": "trunk_ground_touch"}
    ),
  }

  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(func=jump_mdp.terrain_levels_jump),
  }

  # Watch from the side, following the robot.
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    entity_name="robot",
    distance=4.0,
    elevation=-12.0,
    azimuth=90.0,
  )

  if robust:
    cfg.events["physics_change"].params = dict(ROBUST_PHYSICS_PARAMS)
    cfg.rewards["speed_after_landing"] = RewardTermCfg(
      func=jump_mdp.speed_after_landing, weight=-2.0
    )
    # Off by default: reward shedding speed in the landing impact (fine-tunes).
    cfg.rewards["landing_brake"] = RewardTermCfg(
      func=jump_mdp.landing_brake, weight=0.0
    )
    robot = SceneEntityCfg("robot")
    cfg.events["dr_trunk_mass"] = EventTermCfg(
      func=mdp.dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
        "ranges": (0.8, 1.35),  # About -8% to +15% of the whole robot.
        "operation": "scale",
      },
    )
    cfg.events["dr_pd_gains"] = EventTermCfg(
      func=mdp.dr.pd_gains,
      mode="startup",
      params={"asset_cfg": robot, "kp_range": (0.9, 1.1), "kd_range": (0.9, 1.1)},
    )
    cfg.events["dr_motor_strength"] = EventTermCfg(
      func=mdp.dr.effort_limits,
      mode="startup",
      params={"asset_cfg": robot, "effort_limit_range": (0.8, 1.1)},
    )
    cfg.events["dr_push"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.5, 3.0),
      params={
        "velocity_range": {
          "x": (-0.3, 0.3),
          "y": (-0.3, 0.3),
          "z": (-0.1, 0.1),
          "yaw": (-0.3, 0.3),
        }
      },
    )

  if pull:
    cfg.events["dr_pull"] = EventTermCfg(
      func=jump_mdp.horizontal_pull,
      mode="reset",
      params={
        "max_force": PULL_MAX_FORCE,
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
      },
    )
    for group in ("critic", "env_factors") if rma else ("critic",):
      cfg.observations[group].terms["pull"] = ObservationTermCfg(
        func=jump_mdp.pull_force,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk",))},
      )

  if agile:
    # For a planner that commands sideways and turning too: start off the centre
    # line and askew on a wider run-up, with random sideways and turning commands
    # on top of the coach's steering, and faster run-ups and higher jumps.
    course = replace(TRAIN_COURSE, runup_width=2.0)
    cfg.scene.terrain = box_jump_terrain(course, num_rows=TRAIN_ROWS)
    cfg.scene.terrain.max_init_terrain_level = 0
    jump = cfg.commands["jump"]
    assert isinstance(jump, jump_mdp.JumpCommandCfg)
    jump.course = course
    jump.vy_limit, jump.wz_limit = 0.8, 1.0
    jump.planar_noise = (0.5, 0.6)
    jump.run_speed = (1.5, 3.5)
    jump.vz_range = (0.5, 2.5)
    cfg.events["reset_base"].params["pose_range"] = {
      "y": (-0.6, 0.6),
      "yaw": (-0.4, 0.4),
    }
    # Turning must follow its own command: with the default weak yaw term, the
    # policy turned at 0.6 rad/s whenever it was told to step sideways.
    yaw = cfg.rewards["track_yaw_rate"]
    yaw.weight = 1.5
    yaw.params["std"] = 0.35
    # Without any gait term, long training ended in a three-legged run with one
    # hind leg tucked up. A feet-air-time reward, fine-tuned onto that policy, was
    # gamed with brief taps; holding the default pose alone, from scratch, still
    # ended with a hind leg held up (in its default pose). So the legs must also
    # step alike, and hold the pose of mjlab's Go1 velocity task.
    cfg.rewards["air_time_variance"] = RewardTermCfg(
      func=jump_mdp.air_time_variance, weight=-10.0
    )
    cfg.rewards["pose"] = RewardTermCfg(
      func=mdp.variable_posture,
      weight=1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "command_name": "jump",
        "std_standing": {r".*_(hip|thigh)_joint": 0.05, r".*_calf_joint": 0.1},
        "std_walking": {r".*_(hip|thigh)_joint": 0.3, r".*_calf_joint": 0.6},
        "std_running": {r".*_(hip|thigh)_joint": 0.3, r".*_calf_joint": 0.6},
        "walking_threshold": 0.05,
        "running_threshold": 1.5,
      },
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    if rma:
      cfg.observations["history"].enable_corruption = False
    cfg.curriculum = {}
    cfg.terminations = {"fell_off": cfg.terminations["fell_off"]}
  return cfg
