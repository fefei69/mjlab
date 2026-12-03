from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg

from .env_cfgs import HISTORY_LENGTH, unitree_go1_box_jump_env_cfg

register_mjlab_task(
  task_id="Mjlab-BoxJump-Unitree-Go1",
  env_cfg=unitree_go1_box_jump_env_cfg(),
  play_env_cfg=unitree_go1_box_jump_env_cfg(play=True),
  rl_cfg=unitree_go1_ppo_runner_cfg(experiment_name="go1_box_jump"),
)

register_mjlab_task(
  task_id="Mjlab-BoxJump-Unitree-Go1-History",
  env_cfg=unitree_go1_box_jump_env_cfg(history_length=HISTORY_LENGTH),
  play_env_cfg=unitree_go1_box_jump_env_cfg(play=True, history_length=HISTORY_LENGTH),
  rl_cfg=unitree_go1_ppo_runner_cfg(experiment_name="go1_box_jump_history"),
)

register_mjlab_task(
  task_id="Mjlab-BoxJump-Unitree-Go1-Robust",
  env_cfg=unitree_go1_box_jump_env_cfg(robust=True),
  play_env_cfg=unitree_go1_box_jump_env_cfg(play=True, robust=True),
  rl_cfg=unitree_go1_ppo_runner_cfg(experiment_name="go1_box_jump_robust"),
)

register_mjlab_task(
  task_id="Mjlab-BoxJump-Unitree-Go1-History-Robust",
  env_cfg=unitree_go1_box_jump_env_cfg(history_length=HISTORY_LENGTH, robust=True),
  play_env_cfg=unitree_go1_box_jump_env_cfg(
    play=True, history_length=HISTORY_LENGTH, robust=True
  ),
  rl_cfg=unitree_go1_ppo_runner_cfg(experiment_name="go1_box_jump_history_robust"),
)

register_mjlab_task(
  task_id="Mjlab-BoxJump-Unitree-Go1-Agile",
  env_cfg=unitree_go1_box_jump_env_cfg(robust=True, agile=True),
  play_env_cfg=unitree_go1_box_jump_env_cfg(play=True, robust=True, agile=True),
  rl_cfg=unitree_go1_ppo_runner_cfg(experiment_name="go1_box_jump_agile"),
)

# The agile task with 0.5 s of actor history and nothing else changed.
register_mjlab_task(
  task_id="Mjlab-BoxJump-Unitree-Go1-Agile-History",
  env_cfg=unitree_go1_box_jump_env_cfg(
    history_length=HISTORY_LENGTH, robust=True, agile=True
  ),
  play_env_cfg=unitree_go1_box_jump_env_cfg(
    play=True, history_length=HISTORY_LENGTH, robust=True, agile=True
  ),
  rl_cfg=unitree_go1_ppo_runner_cfg(experiment_name="go1_box_jump_agile_history"),
)


def _rma_runner_cfg(actor: str, experiment: str) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_go1_ppo_runner_cfg(experiment_name=experiment)
  cfg.actor.class_name = f"mjlab.tasks.box_jump.rma:{actor}"
  cfg.obs_groups = {
    "actor": ("actor", "env_factors", "history"),
    "critic": ("critic",),
  }
  return cfg


# The agile task with rapid motor adaptation (`rma.py`). PPO trains the teacher
# task; the other task is the same environment with the actor that is deployed.
# The "Pull" pair also randomizes a constant pull on the trunk in training.
for _name, _pull in (("Rma", False), ("Rma-Pull", True)):
  for _suffix, _actor in (("-Teacher", "RmaTeacher"), ("", "RmaStudent")):
    register_mjlab_task(
      task_id=f"Mjlab-BoxJump-Unitree-Go1-Agile-{_name}{_suffix}",
      env_cfg=unitree_go1_box_jump_env_cfg(
        robust=True, agile=True, rma=True, pull=_pull
      ),
      play_env_cfg=unitree_go1_box_jump_env_cfg(
        play=True, robust=True, agile=True, rma=True, pull=_pull
      ),
      rl_cfg=_rma_runner_cfg(_actor, "go1_box_jump_agile_rma" + "_pull" * _pull),
    )
