# Progress

## Milestones

| # | Milestone (from [plan.md](plan.md)) | Status | Notes |
|---|---|---|---|
| 1 | Baseline: train Go1 velocity tracking | Done | The flat-terrain run from 2026-11-10 tracks velocity commands. It is an undamaged policy without history, so it is a reference point, not row 1 of the experiments table. |
| 2 | Damage injection | Started, on hold | Mid-episode motor faults for the walking task (`mdp.motor_fault`, 2026-11-24). No calf cut. On hold until the box jump is stable under gravity and friction alone; then motor faults join the box jump. |
| 3 | Meta-RL policy | Done for the box jump | Jump policies: no history, history, robust (2026-11-25) and agile, which also follows sideways and turning commands (2026-11-26); the agile one retrained on 2026-11-29 to run on four legs (6.15). For leg damage: preliminary P1, P2 and a fault-score policy, 3,000 iterations each (2026-11-24). |
| 4 | Planner | Done for the box jump | MPPI with simulator rollouts and online gravity and friction estimates ([ideas.md](ideas.md), 6.13). About 1 s of compute per re-plan, so the simulated robot waits for it: not real time. The walking task's planar MPPI and residual model are from 2026-11-11 to 11-20. |
| 5 | Evaluation and demo | In progress | Constant gravity and friction unlike nominal ([ideas.md](ideas.md), 6.14), four-legged agile policy. Gap 0.5 m, box 0.5 m to the side, 64 robots: gravity 7, friction 0.3: fixed / online / true 56 / 92 / 97%; gravity 12, friction 1.0: 77 / 94 / 95%. Videos `logs/mppi/sim_mppi_constant_g7_rows.mp4` (gap 0.6) and `sim_mppi_constant_g12_gap05_rows.mp4`. At gap 0.6 the policy cannot reliably make the jump at gravity 11 to 12. |

Still to set: the deadline and checkpoint dates.

## Setup

- **Training PC:** one RTX 5080, reached over SSH. Rendering works headless, so videos can be recorded without a display.
- **Code:** the fork `fefei69/mjlab` is the remote `origin`, and `mujocolab/mjlab` is `upstream`. Project work goes on the branch `dev`, pushed to `origin`. cpw is the only developer so far.
- **Version:** commit `936f7a1`, which is mjlab v1.6.0 plus 60 commits, with MuJoCo and MuJoCo Warp 3.16.
- **Training budget:** 10,000 PPO iterations with 4096 environments take 1 h 14 min, so several runs fit in a day.
- **Results:** everything under `logs/` is ignored by git and exists only on the training PC.
- **Shared baseline:** the final baseline checkpoint and its fitted planar model are also in the repository, in `mppi/checkpoints/go1_flat_baseline/`, and the demos load them from there by default.
- **Running tests on the training PC:** its shell puts ROS on Python's path, and pytest then fails before it starts. Run tests as `env -u PYTHONPATH uv run pytest mppi/tests`. `make check` needs no such change.

## Log

### 2026-12-12

- **The presentation was given on 2026-12-10.** cpw finished the second report outside this repository: that version has the authors, the AI and Society section and a paragraph on the course's lectures at the end of Related Work. `notes/report2/report.tex` is the version before those three additions; its results, figures, limitations and remaining work are the same.

### 2026-12-10

- **Training video of the final method's policy** (cpw's request; no video was recorded when it trained): `logs/mppi/training/rma_training_mujoco.mp4`, four rows, the RMA run's checkpoints after 0, 500, 1,000 and 10,000 iterations on one course of the training task (`ideas.md` 6.26, Videos). Untrained it stands still, at 500 it runs and stops before the gap, from 1,000 it jumps and lands. The same four runs rendered in Blender: `logs/mppi/training/rma_training_blender.mp4`.
- **The training's 4,096 parallel robots in one video** (cpw's request): `logs/mppi/training/rma_training_parallel_mujoco.mp4`, the training task run as trained with the final checkpoint, every robot drawn on its own copy of its course, the camera pulling back from one robot to all of them (`ideas.md` 6.26, Videos). Also rendered in Blender: `rma_training_parallel_blender.mp4`. With every robot's velocity command as a green arrow: `rma_training_parallel_cmd_mujoco.mp4` and `rma_training_parallel_cmd_blender.mp4`.

### 2026-12-09

- **Questions after the presentation** (cpw takes them, two minutes): [presentation_qa.md](presentation_qa.md) has the eight most likely questions with spoken answers, shorter ones, and the numbers to have at hand.
- **The 10 N video with the force drawn** (cpw's request): `logs/mppi/blender/none_vs_ours_side10_force.mp4`, the two rows of `none_vs_ours_side10.mp4` (no adaptation 10%, both levels 90%) with a red arrow on the robot for the pull and "10 N pull" beside it. New options of `mppi/blender_scene.py`: `--pull-arrow` now also works for videos, `--pull-label` (`ideas.md` 6.26, Videos).

### 2026-12-08

- **A night of experiments on the tilted course** (cpw's request, `ideas.md` 6.26). Two more seeds of the main table: the fixed and residual planners now have 128 to 160 runs per cell. Neither / policy only / planner only / both: nominal 82 / 85 / 81 / 82, gravity 7 55 / 65 / 89 / 83, gravity 12 40 / 71 / 48 / 84, 10 N 10 / 31 / 78 / 90, 5 N 61 / 72 / 79 / 85, 15 N 0 / 0 / 56 / 75, gravity 7 with the pull 2 / 6 / 70 / 83, gravity 12 with the pull 9 / 44 / 41 / 77.
- **The conclusions hold; one earlier finding does not.** The residual's cost of about 10 points at nominal physics was noise (85% to 82% on 160 runs). The worst condition with both levels is now 75% (15 N).
- **One cell varies between seeds more than independent runs would:** gravity 7, no history, fixed planner, 31% to 78% over five batches of 32. Every other cell spreads as binomial draws do, and a robot's index does not predict its outcome.
- **Report updated in the working tree** (not committed): the table, the figure and every number quoted from them, the run counts, the sentence on the residual's cost at nominal physics, and a sentence on the cell above. Four pages. `logs/report2_latex.zip` rebuilt.
- **Screens, one seed of 32 runs per cell, not in the report:**
  - *Weak motors* (rear right knee at 50%, 25%, 0%; all motors at 70%): the residual planner does not help (62% against 70% fixed over the cells that are not zero), a planner told the true limits does (79%), the RMA policy does (79% against 60%). A dead knee fails everything.
  - *A pull that starts after the first landing:* followed by the residual only with forgetting (69% against 55% without and 50% fixed); forgetting costs 12 points when the pull is constant.
  - *Friction:* 0.8 costs nothing; at 0.6 neither 25%, policy only 66%, planner only 9%, both 75%.
- **Videos for the slides** (Blender, `logs/mppi/blender/`): no adaptation against both levels in two rows under 10 N, 15 N, and gravity 12 with 10 N (`none_vs_ours_*.mp4`); the four combinations at gravity 12 with 10 N (`tilt_seq_g12side10_rows.mp4`). All labels carry the final rates.
- The wrappers and queue scripts of the night are in `logs/mppi/tilt_seq/night_2026-12-08/`; the weak motors and the late pull are not options of `mppi.sim_mppi` yet.
- **A first figure for the report** (cpw's request): one jump under the 10 N pull in two rows, without adaptation (the plan reaches the next box, the robot is pulled off the tilted one) and with both levels (it lands), rendered in Blender with the pull drawn as arrows; top of the first page's right column. `mppi/blender_scene.py` got options for such a still. To stay at four pages the course's figure and the results' figure are one column wide now (`mppi.plot_tilt_seq --narrow`). `ideas.md` 6.26, last part.

### 2026-12-06

- **Tilt sweep repeated with the feet counted** (`ideas.md` 6.22, `logs/mppi/tilt_feet/`). Pooled with the first sweep (128 runs per cell, friction 0.3, explicit estimates; neither / policy only / planner only / both): 10 degrees 46 / 51 / 85 / 71%, 12.5 degrees 13 / 25 / 44 / 55%, 15 degrees 0 / 4 / 5 / 40%. With every foot required on the box (64 runs): 30 / 45 / 70 / 64%, 6 / 17 / 25 / 53%, 0 / 2 / 0 / 27%. Same order of the methods under either measure.
- **The feet measure is far from success where the robot does not slide:** at 15 degrees and friction 1.0, 92 / 88 / 94 / 92% success and 31 / 52 / 27 / 59% with every foot on.
- **`mppi.plot_tilt`** pools several directories, takes `--measure feet_on` and prints its table.
- **A comment on the preliminary report** asks for MPPI's compute time against the control rate, for tests on changes seen and not seen in training, and why a Go1 (`ideas.md` 6.24). cpw: no real-robot tests are planned.
- **The planner is not real-time.** One re-plan takes 0.73 s for one robot (0.63 s with 16 samples: the 100 steps of the rollout set it), against 0.1 s between re-plans, and every evaluation so far has the simulation wait for it.
- **How much planning time the jump tolerates** (`mppi.sim_mppi --plan-delay`, `mppi.plot_plan_delay`, 64 runs per cell): little is lost up to 0.1 s per plan; at 0.14 s gravity 12 has lost 20 to 35 points, at 0.2 s the nominal case is at 72%, from 0.3 s the jump fails (6% nominal; 30 to 41% for the adaptive planners at gravity 7, friction 0.3). So about 7 times faster is needed.
- **The fixed planner's loss at gravity 7 and friction 0.3 depends on the re-plan period:** 58% every 0.1 s, 94% every 0.2 s. At gravity 12 the same change costs every planner about 45 points, so it is not a better setting, but the size of that cell's gap is not only the model's error.
- **Report** (`notes/report2/`): the reason for the Go1, the planner's compute time, what is inside and outside training, the tilted box (new table) and what success counts. To stay at four pages: the flat-history policy is now one sentence, the pull's table is folded into the policy-by-planner table, and the paragraph on the residual's clip is gone.
- **Tilted boxes in a row (ideas 6.23, 6.25).** cpw's main result and demo: three 2.5 m boxes rolled 20, -20, 20 degrees, jumped without stopping. Why the hind feet hung on landing: the planner's take-off speed stayed near its starting value, the policy lands where it is told; `--start-vz 2.0 --goal-margin 0.4 --w-terminal 20` lands every foot, `--pause 0` goes on without stopping. Main table (96 runs; neither / policy only / planner only / both, residual planner): 10 N sideways 14 / 34 / 76 / 91, gravity 12 40 / 75 / 46 / 82, gravity 7 66 / 64 / 90 / 84, nominal 86 / 89 / 79 / 78. Each level alone fails a different condition; both stays at 78% or more. Four-row video `logs/mppi/seq_tilt/tilt_seq_side10_rows.mp4`. The report still has the single-box tables and the old planner setting.
- **Report rewritten around the tilted boxes in a row** (`notes/report2/`, cpw 2026-12-07): the single-box tables are out; new scene figure (`scene_seq_figure.tex`, `render_scene.py --next-pad ...`), main table and bar figure (`mppi.plot_tilt_seq`). AI and Society, the team's names and the relation to the class are left blank for cpw. The version before is in the session's scratchpad only (`report_before_tilt_seq.tex`); `git diff` has it too.
- **Eight conditions on the tilted course, and Blender renders** (2026-12-07, ideas 6.25): added gravity 12 with the pull (8 / 38 / 42 / 72: the condition that needs both), gravity 7 with the pull (2 / 5 / 75 / 80), pulls of 5 and 15 N (59 / 72 / 78 / 84 and 0 / 0 / 59 / 78). Report at 4 pages with them; figure `logs/mppi/tilt_seq_sweep.png` (bars and success against the pull). Blender: the report's Fig. 1 and two videos in `logs/mppi/blender/`.

### 2026-12-05

- **Decision (cpw): no training on slopes.** The tilted landing box is the change training did not anticipate; the policies stay as they are, so that the gap to adapting at the policy only shows (`ideas.md` 6.22).
- **Tilt and friction sweep** with the four planners, 64 runs per cell. The planner's explicit estimates are what handle the slope (50% to 83% at 10 degrees and friction 0.3); the RMA policy alone gains little; at the edge (15 degrees, friction 0.3) neither 0%, policy only 6%, planner only 6%, both 44%. Away from the edge the planner alone is ahead of both, and the learned residual does not help.
- **Figures:** `mppi.plot_tilt` (success against tilt, or against friction), sharing its drawing with `mppi.plot_change_distance`; a test of the tilted box's top.
- **Jumps in a row** (`ideas.md` 6.23): the course takes further landing boxes and the command and planner follow them jump by jump. Probe on level boxes: every robot that starts the second run-up lands the second jump, but only half start it.
- **"Success" has counted the trunk, not the feet.** Half of the nominal landings rest with the hind legs hanging off the box's near edge (100% success, 44 to 47% with every foot on). The evaluations now save `feet_on`; the tilt sweep is being repeated with it.

### 2026-12-04

- **The pull-randomized RMA policy on changes its training did not have** ([ideas.md](ideas.md), 6.20), 64 runs per cell, fixed / explicit / residual / true: 20 N sideways 47 / 50 / 36 / 62%; 20 N backward 92 / 84 / 89 / 92%; gravity 7, friction 0.3 plus 15 N downward 95 / 100 / 98 / 98%, plus 15 N upward 80 / 94 / 100 / 95%. The planner covers the upward force (+20 ± 5 with the residual), has no room on two cells, and does not cover the 20 N sideways pull (residual below fixed). So "the planner covers what training left out" holds in some cases, not in general. Not yet in the report.
- **Blender renders of a run** (cpw liked DIAL-MPC's look and asked for our own colors): `mppi/scene_export.py` records one robot's run (`mppi.sim_mppi --export`), `mppi/blender_scene.py` renders it with Cycles: white robot, dark studio, sampled rollouts white to orange by cost, the plan followed in green with its four foot paths, the path driven in white. Blender 4.5.17 LTS is in `/home/cpw/opt/`, outside the repository; about 1.5 s per frame on the RTX 5080. First clip `logs/mppi/blender_g7_mu03_side8_rma_residual.mp4`.
- **A change mid run-up, against how late it comes** ([ideas.md](ideas.md), 6.21; cpw's test of "two levels adapt faster"): gravity 7, friction 0.3 switched on d metres before the edge, d from 3.0 to 0.0 m, 64 runs per cell, figure `logs/mppi/change_distance.pdf`. Three regimes: with 0.23 s or more before the jump is committed (d of 1.0 m and up) the baseline is at 66 to 83% and the RMA policy alone at 92 to 98%; with 0.13 s or less (0.5 and 0.75 m) every method is between 69 and 88%; after the commitment (0.25 m and less) the change does no harm. Both levels are not faster than the policy alone at any d, so the hypothesis is not supported for this change. The planner's residual got a forgetting factor (`--residual-forgetting`, default 1); with 0.96 it barely adapts here.
- **Where the task is hard** ([ideas.md](ideas.md), 6.22): the grid of gravity 7 / 9.81 / 12 by friction 1.0 / 0.3 is complete. With a fixed planner the policy without history fails only at gravity 7 with friction 0.3 (56%; either alone 100% and 98%), and gravity 12 with friction 0.3 is at 92%, so that cell shows no gain from either level. On level boxes friction is not a limit by itself.
- **A tilted landing box** (cpw's idea; [ideas.md](ideas.md), 6.22): the course takes `pad_roll` and `pad_pitch` (default 0), `mppi.sim_mppi --pad-roll`. Probe with the policies as they are, 32 runs per cell, fixed planner / planner told the true values: at friction 1.0 they land at 10, 15 and 20 degrees (81 to 100%); at friction 0.3, 10 degrees 50 / 78% (no history) and 69 / 62% (RMA), 15 degrees 0 / 6% and 0 / 38%, 20 degrees 0%. So on a slope friction alone is a limit, and near it both levels were needed. Retraining with tilted boxes is the next step if taken up.
- **Deadline:** cpw said on 2026-12-04 that 6 days are left.

### 2026-12-03

- **Final-demo videos** (`logs/mppi/`, two-by-two: rows no history and RMA, columns fixed and residual planner): `demo_g7_mu03_2x2.mp4`, `demo_side12_2x2.mp4`, `demo_g7_mu03_side8_2x2.mp4`. One robot per panel, picked to show the outcome meant for the cell, with the cell's success rate in the label. The video overlay now names the planner's physics and shows the pull (`mppi/sim_mppi.py`).
- **A compound change where the two levels add up** ([ideas.md](ideas.md), 6.19): gravity 7, friction 0.3 plus an 8 N sideways pull, 128 robots per cell. Fixed / explicit / residual / true: no history 16 / 59 / 82 / 88%, RMA 45 / 52 / 98 / 99%. Neither level 16%, policy only 45%, planner only 82%, both 98%. With 4 N the RMA policy alone reaches 98%; a 6 N backward pull leaves every cell at 95% or more.
- **This revises question 3:** the levels overlap on a change of one kind (6.18) and add up on a compound change. Not yet in the report.
- **Sweep of compound changes** ([ideas.md](ideas.md), 6.19, table there). Policy without history against RMA, both with the residual planner: gravity 7, friction 0.3 plus 4 / 6 / 8 / 10 N sideways 92 / 89 / 82 / 80% against 100 / 98 / 98 / 97%, so the step from "planner only" to "both" is there at every pull size and grows with it. With a mass change added it is absent (94% against 95%). The control at gravity 12 with a 12 N pull does not settle it (78% against 88%, 64 runs each).
- **RMA with the pull randomized in training** ([ideas.md](ideas.md), 6.20; cpw asked whether domain randomization alone would do). Tasks `Mjlab-BoxJump-Unitree-Go1-Agile-Rma-Pull-Teacher` and `...-Rma-Pull`: a constant horizontal force on the trunk drawn at each reset, any direction, 0 to 15 N, seen by the critic and the teacher's encoder. Run `logs/rsl_rl/go1_box_jump_agile_rma_pull/2026-12-03_18-58-02_rma_pull_teacher`, 1 h 31 min. Fixed planner, policy alone: gravity 7, friction 0.3 plus 8 / 10 N sideways 100 / 98% (RMA 45 / 0%), so the compound change of 6.19 no longer needs the planner; there the residual planner now lowers success to 84 / 86%. At nominal gravity and friction the policy alone is not enough: 9 / 12 N sideways 84 / 69% (RMA 69 / 47%), 12 N backward 88%; the residual planner brings 12 N sideways to 84% and 12 N backward to 98%. Nominal with a fixed planner 88% (RMA 94%, no history 100%). Reading: a change that is randomized in training moves to the policy's level; the planner's level covers what training left out. Not yet in the report.
- **Both background jobs were stopped once** when the VS Code session that started them ended (18:19); restarted from the tmux session.

### 2026-12-02

- **Framing kept (cpw):** the project is still a planner and a policy that both adapt. Motor faults are future work; the policy with history is the work to do now.
- **Policy with history trained:** task `Mjlab-BoxJump-Unitree-Go1-Agile-History`, the agile task with 25 steps (0.5 s) of history on every actor input except the command and the course (1207 inputs instead of 55), nothing else changed. Same seed, 4096 robots and 10,000 iterations as the policy without history; 1 h 35 min. Run `logs/rsl_rl/go1_box_jump_agile_history/2026-12-02_11-11-52_hist25`. It learned more slowly and ended slightly lower: 87% of training episodes on the box against 90%.
- **The planner's copies now get the policy's memory** ([ideas.md](ideas.md), 5.4): `SimMppi.load` copies every observation history buffer from the robot, and recomputing a copy's observations replaces the newest frame instead of adding one. Checked with an early checkpoint: a copy's observations (all 1207) equal the robot's to 1e-4 after loading and over six further steps with the same actions, with and without a (zero) residual.
- **Two-by-two table filled** ([ideas.md](ideas.md), 6.17; 64 robots per cell; fixed / explicit / residual / true). Four gravity, friction and mass cells pooled: no history 67 / 93 / 92 / 94%, history 48 / 86 / 86 / 88%. Sideways pulls: 66 / 63 / 81 / 80% against 63 / 63 / 84 / 84%. 12 N backward pull: 72 / 67 / 97 / 91% against 16 / 11 / 0 / 0%. Nominal: 100% in every mode against 84 to 92%.
- **Reading:** the first policy with history does not adapt better by itself and is the weaker jumper at nominal dynamics, so the comparison is confounded; the planner's residual carries over to it with only the features retrained (48% to 86%); the two levels do not add up yet. The copies' handling of the history is not the cause: with true dynamics they predict this policy's landing to under 1 cm.
- **The evaluation ran twice by mistake** (started by hand and by a waiting script), at the same seeds. Same-seed cells of 32 robots differed by up to 13 points, and by 28 in one, so the simulation is not repeatable at a fixed seed.
- **Second preliminary report:** `notes/report2/report.tex`, IEEE format, 4 pages with about 0.3 of a page free for the AI and society section, which is not written. It keeps the framing of two levels that adapt and reports the policy with history as a first, negative result.
- **RMA, chosen by cpw, built, trained and evaluated** ([ideas.md](ideas.md), 6.18). A base policy with a latent encoded from the true values of what is randomized (phase 1, PPO, 1 h 28 min), then an adaptation module that estimates the latent from 0.5 s of history (phase 2, regression, 13 min). Code: `src/mjlab/tasks/box_jump/rma.py`, tasks `Mjlab-BoxJump-Unitree-Go1-Agile-Rma-Teacher` and `...-Agile-Rma`, `mppi/train_jump_adaptation.py`. Checkpoints: `logs/rsl_rl/go1_box_jump_agile_rma/2026-12-02_16-13-49_rma_teacher/model_9999.pt` (teacher) and `student.pt` (deployed) in the same folder.
- **RMA results** (fixed / explicit / residual / true). Gravity, friction and mass, four cells pooled: 89 / 95 / 92 / 93% (no history 67 / 93 / 92 / 94%). Sideways pulls 58 / 59 / 81 / 85%. Backward pull 86 / 84 / 94 / 97%. Nominal 94 / 98 / 97 / 97%. With the latent held at its value for the design dynamics and a fixed planner, the four cells drop from 89% to 38% (2% and 5% at gravity 7, friction 0.3).
- **Reading:** the policy adapts by itself to the kinds of change it was trained on, and the adaptation module is the cause; it does not adapt to a pull; the two levels overlap and do not add up (92 to 95% together, 92 to 94% with the planner alone); only the planner's residual handles the pull, under every policy. Gravity 12 stays near 90% with any combination.
- **Report updated** for RMA: method, the policy-by-planner table with three policies, abstract and conclusion. Four pages, about 0.1 of a page free, so the AI and society section will need cuts elsewhere.
- **A picture of the task for the report** (cpw asked for one): `notes/report2/scene.jpg`, one planned jump with the robot at four instants, from a fixed camera; `render_scene.py` renders it and prints where course points fall in the image, and `scene_figure.tex` adds the labels. `make_env` takes `args.viewer` for a camera other than the chase camera.

### 2026-12-01

- **`dev` pushed to `origin`** up to `75f1766d6`; cpw is the only developer for now.
- **What the box jump still lacks (cpw):** both of the plan's type-agnostic adaptations. The agile policy has no history, and the planner's "online" mode uses estimators that are told gravity and friction are what changes. Decision: a residual with features learned offline and coefficients fitted online, as in Neural-Fly, added to the simulator rollouts ([ideas.md](ideas.md), 6.16). A policy with history, for cells 2 and 4 of the two-by-two table, is still to train.
- **Step 1 of 4 done: the residual signal is clean** (`mppi/collect_jump_residual.py`). A nominal twin stepped from the robot's state reproduces it exactly at nominal physics; a gravity change shows as 0.90 × (9.81 − g) on the trunk with 0.2 m/s^2 unexplained, a mass change as predicted, low friction when feet slip (6.16).
- **The planner's copies never matched the robot's centre of mass:** the task's startup shift of up to 3 cm was drawn separately for the robot and for each copy, in every mode of every `sim_mppi` result so far (6.16).
- **Decided with cpw:** the planner's copies get the designed centre of mass; the robot keeps its random shift as one more unknown. Earlier `sim_mppi` tables used shifted copies.
- **Step 2 of 4 done: coefficients fitted on the run-up predict the jump** (`mppi/learn_jump_residual.py`, 6.16). On 946 held-out episodes with gravity, friction, mass and centre of mass all changed, the trunk's built-up velocity error in flight falls from 0.54 m/s (nominal simulator) to 0.11 (0.09 if fitted on the jump itself), and the forward error after a low-friction landing from 0.69 to 0.16.
- **Bug found: every planner rollout started from a stale observation,** the one cached at the end of the previous rollout, so its first action was wrong, in every mode of every `sim_mppi` result so far. Fixed in `SimMppi.load` (6.16).
- **The features now see the nominal twin's foot forces during the step,** not the robot's measured ones: a simulated copy has the former. Data re-collected, features retrained; flight error 0.08 m/s (was 0.11), step 2's table in 6.16 updated.
- **Step 3 of 4 done: with the residual the copies predict the landing as well as with the true gravity and friction** (`mppi/check_jump_prediction.py`, 6.16). Landing-point error 0 to 0.6 s before take-off, with gravity, friction, mass and centre of mass all changed: 0.144 m nominal, 0.094 explicit estimates, 0.076 residual, 0.087 true gravity and friction. With gravity and friction alone the explicit estimates lead, 0.062 against 0.072 m.
- **The learned features did not carry over to a kind of change they were not trained on:** under a 20 N backward pull the residual predicted worse than the nominal copies. Three fixed features were added, a constant trunk acceleration per world axis (Neural-Fly's constant feature); the outcome is then predicted right 91% of the time against 54% (6.16).
- **Step 4 of 4 done: success table** (6.16; 64 robots per cell; fixed / explicit / residual / true). Four cells with gravity 7 or 12, with and without a mass change, pooled: 67 / 93 / 92 / 94%. Three cells with a 9 to 12 N pull, pooled: 68 / 64 / 86 / 83%.
- **Low-friction weakness traced (cpw asked for this first):** the residual planner slid off the far end of the box at gravity 7, friction 0.3 (84% against 97% explicit). The clip on scaled residuals (8, about 5 m/s^2) cut the sliding itself; at 30 the cell is 95% and the 12 N backward pull went from 84% to 97%. A structural part remains: the copy's friction is 1.0, so the correction during a slide is the difference of two large brakings, and the slide is still predicted 0.05 m short (6.16).
- **`sim_mppi` has a `residual` mode** (nominal copies plus the residual, coefficients fitted on the run-up; 18% more time per re-plan), `--pull` and `--trunk-mass`.
- **Next (for cpw to pick):** a video of the pull case; forgetting in the fit, for a change in the middle of a run; motor faults; the policy with history.

### 2026-11-30

- **Gap 0.5 m for the demo** (cpw agreed to try it): at gap 0.6 even true values failed up to 56% at gravity 11 to 12, so nothing could be compared there. At 0.5 true values reach 94 to 100% in every cell tried, and fixed values fail on both sides: gravity 7, friction 0.3: 56 / 92 / 97%; gravity 12, friction 1.0: 77 / 94 / 95% (fixed / online / true, two seeds × 32 robots; [ideas.md](ideas.md), 6.14). Video for gravity 12: `logs/mppi/sim_mppi_constant_g12_gap05_rows.mp4`.
- **Videos re-recorded** (`sim_mppi_constant_g7_rows.mp4`, `sim_mppi_constant_g12_gap05_rows.mp4`): rows labelled Baseline (nominal), Ours (online estimates), Oracle (true physics); all 256 sampled rollouts drawn, and the plan being followed is now the rollout of the updated plan, not sample 0 (6.14). The baseline rows are picked failures, said so in 6.14.
- **Landings sit just past the near edge in every mode, true values included:** the hind feet hit the box's front face and the robot climbs up. The planner's goal cost is flat from 6.15 m on (`goal_margin` 0.15) and the policy was trained to land 0.05 to 0.3 m past the edge (6.14).
- **Next:** `goal_margin` 0.35 against 0.15, with a check at 1,024 samples, at gravity 12, friction 1.0 and gravity 7, friction 0.3; then the full gravity × friction sweep at gap 0.5; then motor faults on the box jump.

### 2026-11-29

- **Demo setting (cpw):** gravity and friction stay constant through the run but differ from nominal; no mid-run change. `sim_mppi` now runs that by default (`--constant-physics`). Results and video in [ideas.md](ideas.md), 6.14: with the three-legged policy (see below), online and true values reached 100% and 97% at gravity 12, friction 0.3; fixed 69%.
- **Friction estimate fixed:** it measured force ratios in world axes, so a hind foot hitting the landing box's side face read as friction 3.4 after landing. It now uses the contact normal (6.14).
- **System figure redrawn** for MPPI with simulator rollouts (`box_jump_system_figure.*`).
- **Three-legged gait found (cpw):** the robust and agile jump policies kept a hind leg up on the run-up ([ideas.md](ideas.md), 6.15; measured with `mppi/gait_stats.py`). A feet-air-time fine-tune and the posture term alone both failed. Fixed with Isaac Lab's Spot air-time variance penalty (weight −10, run-up only) plus the posture term, trained from scratch for 10,000 iterations: every foot in contact 22 to 31% of the time, 23 to 43 N.
- **Sweep over gravity 7 to 12 and friction 0.3 to 1.0** with the four-legged policy (6.14, table there). Fixed values fail clearly only at gravity 7, friction 0.3: 44%, against 97% online and true. At gravity 11 to 12 on friction 0.6 and 1.0 all modes land 45 to 90%, with about 15 points of run-to-run noise. Video `logs/mppi/sim_mppi_constant_g7_rows.mp4`.
- **Friction estimate fixed again:** slip threshold 0.15 to 0.5 m/s. Gripping feet move faster than 0.15 m/s at touch-down, which pulled the estimate down to 0.43 for a true 1.0; now 0.86 (6.14).

### 2026-11-28

- **MPPI with simulator rollouts made standard** at cpw's request: no repeated rollouts under perturbed physics, no mean-plus-spread cost, no elite set, no uniform samples. Only MPPI's own parameters were tuned: λ 3, 256 samples, 2 s horizon, noise ×1 ([ideas.md](ideas.md), 6.13). Faster (1 s against 2 s per re-plan) and better (88 / 100 / 100% against 47 / 75 / 72%).
- **A case where fixed values fail, with the change mid-run:** gravity 12, friction 0.3, gap 0.6 m, box 0.5 m to the side: 72 / 91 / 94%. Online trails true because the gravity estimate has not settled when the change comes 1 m before the edge.

### 2026-11-26 to 11-27

- **Landing box off to the side** and an **agile jump policy** that follows sideways and turning commands ([ideas.md](ideas.md), 6.12). The first run coupled turning to sideways steps; a stronger yaw reward fixed it.
- **First MPPI with simulator rollouts** (`mppi/sim_mppi.py`): plans the run-up speed, steering, take-off time and vz by rolling the policy out in copies of the robot.

### 2026-11-25

Whole-robot gravity estimate, robust jump policies, the touch-down fix and two-run braking calibration: [ideas.md](ideas.md), entries 6.10 and 6.11. Committed in `0337e3726` and `b375bf7fd`.

### 2026-11-24

**Change of direction (cpw):** the main demo is now a run-up along a long box and a jump onto a smaller box, with friction and gravity changing while the robot runs, so it has to adapt fast enough to land on the box. Motor faults become a bonus task. Demo numbers (box sizes, gap, how far and when gravity and friction change) are not set yet.

**Can the current framework do it? No.** Checked against the code:

- **No jump skill.** Every policy only tracks a planar velocity command on flat ground (baseline up to 3 m/s forward, P1 and P2 up to 1 m/s).
- **The planner can't predict a jump.** The planar model has no height and no flight phase.
- **The flat-task policies see no terrain.** The rough Go1 task already has a 1.6 x 1.0 m height scan, and mjlab has box terrains.
- **Gravity can't vary per robot yet.** `Simulation.expand_model_fields` only handles top-level model fields, and gravity lives in `model.opt`. MuJoCo Warp itself allows per-world gravity (`opt.gravity` is a batched array), so this is a small patch.
- **The policy sees only gravity's direction.** Its gravity input is a unit vector, so g's size is visible only through how the body moves.
- **Friction is already randomized per robot** (foot friction 0.3 to 1.5, at startup). Changing it mid-run is a step event like `motor_fault`.

What carries over: the MPPI core, the batched online residual, history-based training (as in P2), step events for mid-run changes, and batched evaluation.

**Scene built** ([ideas.md](ideas.md), entry 6.3, with the numbers and why):

- The course is a terrain tile (`src/mjlab/tasks/box_jump/course.py`): a 6 m run-up box, a 0.5 m gap and a 1 x 1 m landing box, all 0.4 m high.
- **Per-robot gravity:** mjlab can now expand `opt.gravity`.
- **`physics_change` step event:** changes gravity and foot friction once, when the robot passes a line.
- **Preview** (`uv run python -m mppi.demo_box_jump`, video `logs/mppi/box_jump_scene.mp4`): the velocity policy runs at the gap at 2.5 m/s, then hits the face of the landing box and drops into the gap.
- **Tests:** `tests/test_box_jump.py`.

All action items for the planner side, plus preliminary versions of S2, S4, P1 and P2 so they could be tested. Details in [ideas.md](ideas.md), entry 3.11, "Sixth" to "Eighth step", and entry 5.7. Committed in `32ac2d2ba` and `2e95e0b3f`; the fault-trained checkpoints are not in git. Videos of three fault cases are in `logs/mppi/fault_r3.mp4`, `fault_thigh.mp4` and `fault_knee.mp4` (training PC only).

- **S2, mid-run motor fault** (`mdp.motor_fault`): one joint per episode, torque scale 0 to 0.5, 80% of episodes, start between 1 and 12 s, undone on reset. The critic sees every joint's torque scale. Preliminary S4 in `FAULT_TRAIN_PARAMS`; the front left knee is held out.
- **P1, P2 and a fault-score policy**, 3,000 iterations each, in `mppi/checkpoints/go1_fault*/`. Under random commands up to 1 m/s, after a dead knee: baseline 82% fall, P1 34%, P2 16%. They are trained only up to 1 m/s (the curriculum widens at 5,000 iterations).
- **R5, per-joint fault score** (`mdp.joint_fault_score`, `mppi/fit_joint_model.py`): a motor below 10% torque is flagged in a median 0.54 s, on the right joint 89% of the time, with 5% of healthy robots raising a false alarm in 20 s.
- **R3, slow down once a joint is flagged** (`demo_circle_race --fault-limits`): full speed when healthy (no false alarms), and after a weak motor as safe as always-slow (0 of 9 falls, against 6 of 9 always-fast). No help with a dead motor on the baseline policy.
- **R1:** the planar residual runs for many robots at once (`num_envs`), and features can be learned offline (`mppi/learn_features.py`); they are 5 to 10% better than the hand-chosen ones on familiar conditions and no better on the held-out joint.
- **The residual's test on fault-trained policies:** where the robot survives with a changed gait, the residual halves the model error (P2, held-out knee, 0.19 to 0.09 m/s), but with three races per cell no difference in falls or progress is reliable.
- **Bug fixed:** the tracker shared motor parameters across robots, so a fault set on one robot changed all of them. Earlier single-robot results are unaffected.

### 2026-11-23

- **Residual: gains now drift slower than offsets** (`ResidualCfg.gain_drift_ratio`, default 1/3, option `--gain-drift-ratio`). On the 30 N pull test the 12-coefficient residual went from 2 falls in 10 runs to 0, off the track 0% (0 to 2%) during the pull, progress 1.83 m/s. Cost: 11 to 24% of steps over the inside edge before the pull, against 0 to 8%. Details and the full table in [ideas.md](ideas.md), entry 3.11, "Third step".
- **Residual plot over time** (`mppi/plot_residual.py`, R2): the correction follows the nominal model's error on all three axes after the pull.
- **First motor faults** (`--fault`, ideas.md entry 3.11, "Fourth step"): faults that change the planar motion also break the gait of the current policy. The 12-coefficient residual cuts the model error by 40 to 60% but most runs still fall.
- **Same faults inside the trained command range** ("Fifth step"): with the knee at 20% no run falls, so speed caused most falls. Where the robot survives, the fault barely changes the planar motion, so the residual has little to fix. Its real test needs a policy trained on faults (P1, P2).

### 2026-11-21

- Wrote the course proposal, [proposal.tex](proposal.tex): repository link, description, tools, algorithms, planned work with experiments and expected results, and preliminary work. The limit is two pages.
- **Not compiled.** There is no LaTeX on the training PC. Its length is an estimate from font metrics: about 1.9 pages at 10 pt with 0.7 in margins. Compile it before submitting.
- **Checked:** every number against the raw run logs and the code, and all seven references against the papers.
- **Still to do before submitting:** put the team members' names in the title block, and commit and push the residual code and these notes, because the proposal links to the branch `dev` and describes work that is not on it yet.
- **Stated as the plan in the proposal, still open in these notes:** motor faults on one leg as the damage ([tasks.md](tasks.md), section 2), and a recovery time of about 2 s as the expected result for the policy with history, taken from "a second or two" in [ideas.md](ideas.md), entry 5.6.
- Drew the system as a LaTeX figure, [system_figure.tex](system_figure.tex): the control chain from task cost to robot, the planner's motion model with its residual and Kalman filter, the feedback paths, and the damage. Shaded boxes are the parts that adapt online. Unlike [system.png](system.png) it does not mark what is built and what is planned.
- **The figure is not compiled either,** for the same reason as the proposal. Its layout was checked with a preview drawn from the same coordinates (`logs/mppi/system_figure_preview.png`, on the training PC only), which shows no overlaps.
- **The figure is now inside the proposal,** inline, so the proposal stays one file to paste into Overleaf. To make room, the title went to one line and the text lost what the figure shows (the rates and command components, where the planner's command goes) plus a few details: the heading term of the cost, the planning-time expected result (still under preliminary work), and the description of the joint-level residual. Estimated length with the figure: 1.91 pages. Still not compiled here.
- **New fact from checking the proposal:** on the healthy robot, before the pull, the 3- and 6-coefficient residuals put the robot over the inside edge of the track in 20 to 30% of the plan steps, by up to 7.5 cm (ten runs each). The fixed model never does. The 12-coefficient residual does so in 0 to 7.5% of the steps.

### 2026-11-20

- Wrote [roles.md](roles.md): five roles, one per person. cpw takes the method role, which is the design of the planner's residual dynamics model. The other four are open.
- No work on the items since 2026-11-12. The task list had not been pushed.
- Put the baseline checkpoint (4.6 MB) and its planar model into the repository, in `mppi/checkpoints/go1_flat_baseline/`, so teammates can run the demos straight after a clone.
- Added item S4, the randomization the policies train on and the held-out set, to the Robot changes role.
- cpw's role now covers a residual model at two levels. The planner's residual comes first. A joint-level residual given to the walking policy as an input comes second, as an exploration ([ideas.md](ideas.md), entries 3.11 and 5.7). Whether this changes the four-way comparison is not decided.
- Sent the roles message to the team. No role picks recorded yet.
- Looked up where the residual idea stands in the literature ([related-work.md](related-work.md), "Online residual models"). cpw chose Neural-Fly as the design to follow.
- Built the first step of the planner's residual model (item R1), described below. Not committed yet.
- Put the residual into the race loop and tested it against a steady pull on the trunk (item R2, first version), described below. Not committed yet.

**Online residual model, first step.** The fitted planar model stays fixed and a residual on top of it is fitted during the run, by Neural-Fly's update: a Kalman filter on a few coefficients, with a leak toward zero. The features are a replaceable part, hand-chosen for now. This step checked it on made-up data only, where the true change is known.

| File | What it does |
|---|---|
| `mppi/residual_model.py` | The residual model, its online update, and three hand-chosen feature sets (3, 6 and 12 coefficients). |
| `mppi/residual_check.py` | Makes up runs with a known change, measures how fast and how noisily the fit follows it, and draws the figure. |
| `mppi/tests/test_residual_model.py` | Five tests, about 3 s. |
| `mppi/planar_model.py` | Changed: the rollout loop is now a shared function, so the corrected model can be rolled out like the fitted one. The race demo runs as before (lap 5.5 s). |

Results with the default settings, 8 runs per number, 12-coefficient features:

| Commands | Change | Model error removed in the first second | In the second | Later |
|---|---|---|---|---|
| Varied | 30% weaker | 51% | 77% | 75% |
| Varied | Steady drift | 58% | 80% | 85% |
| Varied | Veer growing with speed | 54% | 72% | 74% |
| Race-like | 30% weaker | 64% | 88% | 89% |
| Race-like | Steady drift | 63% | 85% | 85% |
| Race-like | Veer growing with speed | 64% | 89% | 90% |

- While the robot is healthy the residual wanders by about a quarter of the nominal model's usual error.
- The target of "about a second" is not met: it is closer to two. The full findings and what stays open are in [ideas.md](ideas.md), entry 3.11.
- Figure: `logs/mppi/residual_check.png`, on the training PC only.

```sh
uv run python -m mppi.residual_check
env -u PYTHONPATH uv run pytest mppi/tests
```

**Residual in the race loop, against a pull on the trunk.** The race demo can now pull on the trunk with a steady force (`--pull`) and plan with the corrected model (`--residual`). The test: healthy for 8 s, then 30 N to the robot's right for 22 s. Ten runs per row, because runs with the same seed differ.

| Planner's model | Falls | Time off the track during the pull | Progress along the track, 15 to 30 s |
|---|---|---|---|
| Fixed | 0 of 10 | 90% (87 to 92%) | 1.64 m/s |
| Corrected, offset per axis | 0 of 10 | 0% (0 to 4%) | 1.73 m/s |
| Corrected, gain and offset per axis | 0 of 10 | 0% (0 to 3%) | 1.73 m/s |
| Corrected, 12 coefficients | 2 of 10 | 0% (0 to 20%) in the runs that stayed up | 2.00 m/s in the runs that stayed up |

- The correction keeps the robot on the track. The fixed model lets it be pulled 0.14 m off the track and stay there.
- The 12 coefficients are not safe yet: when the pull starts the planner brakes hard and swings its commands, and the robot fell in 2 of 10 runs. The offset alone is smooth. The likely cause and a scratch test of a fix are in [ideas.md](ideas.md), entry 3.11, "Second step".
- On the healthy robot the correction makes the commands jumpier, and with the offset alone the robot is over the inside edge 28% of the time, by up to 6 cm.
- Changed files: `mppi/demo_circle_race.py` (the two options, three more readouts in the video panel, and a fix to a lap counted at the start), `mppi/tracker.py` (`pull_trunk`), `mppi/residual_model.py` (the list of feature sets moved here).
- Videos, on the training PC only: `logs/mppi/pull_compare.mp4` (fixed model beside the offset correction), `logs/mppi/pull_fixed.mp4`, `logs/mppi/pull_corrected.mp4`, and `logs/mppi/pull_command_fall.mp4` (a fall with the 12 coefficients).

```sh
uv run python -m mppi.demo_circle_race --pull 0 -30 --out logs/mppi/pull_fixed.mp4
uv run python -m mppi.demo_circle_race --pull 0 -30 --residual offset --out logs/mppi/pull_corrected.mp4
ffmpeg -i logs/mppi/pull_fixed.mp4 -i logs/mppi/pull_corrected.mp4 \
  -filter_complex "[0:v]pad=iw+8:ih:0:0:black[l];[l][1:v]hstack" logs/mppi/pull_compare.mp4
```

### 2026-11-12

- Worked out how the policy and the planner would each adapt online: history conditioning as black-box meta-RL, and a residual on the planar model re-fitted by least squares ([ideas.md](ideas.md), entries 5.6 and 3.11). Nothing built.
- Drew the system figure, shown at the top of [ideas.md](ideas.md).
- The comparison for the final experiments is now a two-by-two of four controllers ([ideas.md](ideas.md), entry 2.1).
- Wrote [tasks.md](tasks.md): action items for the four teammates to pick from. Which change to test on is still open ([tasks.md](tasks.md), section 2).

### 2026-11-11

- Read the plan and checked its claims about mjlab against the code. Everything it lists as built in exists. The review's suggestions are in [ideas.md](ideas.md), sections 3 to 6.
- Read the LLA-MPPI paper, the closest prior work. Summary in [related-work.md](related-work.md); what we take from it is in ideas.md, entries 2.5, 2.6 and 3.3.
- Discussed how to frame the contribution (ideas.md, entries 1.1 and 1.2).
- Discussed which task to build the planner on first: racing or box pushing (ideas.md, entry 3.4). Not decided.
- Created the branch `dev` from `main` at `936f7a1`.
- Started this notes folder.
- Built two MPPI demos on the undamaged baseline policy, described below. The leg-damage parts of the plan (chop event, history policy) are not started.

**MPPI demos.** In both, MPPI plans velocity commands (forward, sideways, yaw rate) and the trained RL policy tracks them. The code is in `mppi/` on the branch `dev`, not committed yet.

| File | What it does |
|---|---|
| `mppi/core.py` | MPPI over a command sequence. It takes any function that scores command sequences. |
| `mppi/tracker.py` | Runs the trained policy under planned commands, and copies simulation state between a real and a planning environment. |
| `mppi/planar_model.py` | The planar motion model `v_next = A v + B u + G s(u) + c` and its least-squares fit. `s(u)` holds speed-dependent terms. |
| `mppi/fit_planar_model.py` | Collects data from the policy and fits the model. |
| `mppi/sweep_commands.py` | Measures what the policy does with commands outside its trained ranges. |
| `mppi/demo_circle_race.py` | Demo 1: race around a circle, planning with the planar model. |
| `mppi/demo_box_push.py` | Demo 2: push a box through goals, planning with simulator rollouts. |
| `mppi/viz.py` | Draws the sampled MPPI rollouts into the videos, colored by cost, plus a text panel with live readouts and a legend. |

*Planar model fit, first version.* This fit used only the command range the policy was trained on (forward −1.5 to 2.0 m/s, sideways ±1.0 m/s, yaw ±0.7 rad/s) and had no speed-dependent terms. 512 robots were driven for 60 s each with commands that change every 0.2 to 3 s. No robot fell. The model steps every 0.1 s.

- **What the fit says:** the robot delivers 99% of a commanded forward velocity and 94% of a commanded sideways velocity or yaw rate, with a time constant of about 0.3 s for linear velocity and 0.1 s for yaw rate. Offsets and cross-coupling are close to zero.
- **How well it predicts**, on robots held out of the fit, against the naive model that assumes the robot moves exactly as commanded:

  | Prediction | Fitted model | Naive model |
  |---|---|---|
  | Position, 1 s ahead (robot travels 0.52 m) | 0.058 m | 0.121 m |
  | Position, 2 s ahead (robot travels 0.95 m) | 0.102 m | 0.192 m |
  | Heading, 2 s ahead | 0.039 rad | 0.047 rad |

- **What it means for the plan:** the plan's risk that "the planar model is too simple" does not show up on the undamaged robot, provided the model includes the response lag.
- **Where it is saved:** `logs/rsl_rl/go1_velocity/2026-11-10_17-04-19/planar_model.json`. That file now holds the wider fit described under "Demo 1, faster version". Running the fit with `--cmd-max 2.0 1.0 0.7 --cmd-min -1.5 -1.0 -0.7 --linear` reproduces this first one.

*Demo 1: circle race, first version.* Track radius 2.5 m, half-width 0.4 m, 30 s. MPPI uses the planar model with a 1.5 s horizon and re-plans every 0.1 s. Its commands were limited to the trained range.

| Planner setting | Average speed | Lap times (s) | Mean distance from centre line | Heading off the track direction |
|---|---|---|---|---|
| Fitted model (the video) | 1.64 m/s | 9.6, 9.6, 9.6 | 0.04 m | 11 deg |
| Naive model | 1.60 m/s | 9.8, 9.8, 9.8 | 0.11 m | 12 deg |
| Fitted model, no heading cost | 1.61 m/s | 9.4, 10.0, 9.9 | 0.38 m | 43 deg |

- **Planning is real time:** 7 ms per plan (2048 samples, 4 rounds), against a 100 ms budget.
- **The lap time was set by the command limits given to MPPI.** An earlier version of these notes called that the policy's yaw-rate limit. That was wrong: 0.7 rad/s is only the range the policy was trained on, and it can turn much faster (see the faster version below).
- **Video:** replaced by the faster version's video.

*Demo 1, faster version.* This is the current default and the current video. A sweep of commands beyond the trained range showed that the policy can do much more than it was trained on, so MPPI's limits were widened.

- **Command sweep** (`mppi/sweep_commands.py`). One robot per command, each ramped in over 2 s and then held:

  | Command | Reached |
  |---|---|
  | Yaw 2.0 rad/s, standing | 1.92 rad/s |
  | Forward 3.0 m/s, straight | 2.81 m/s |
  | Forward 4.0 m/s, straight | 3.22 m/s |
  | Forward 3.0 m/s with yaw 1.4 rad/s | 2.48 m/s and 1.09 rad/s |

  Robots started to fall at forward commands of 3.75 m/s.
- **New command limits:** forward −1.5 to 3.0 m/s, sideways ±1.0 m/s, yaw ±1.5 rad/s. They come from the fit's stress test, which drives 512 robots for 60 s with abrupt random commands. Inside these limits 0 to 2 robots fell (three runs). With limits of 3.5 m/s and 2.0 rad/s, 19 fell, and with 4.0 m/s, 39 fell.
- **Model:** re-fitted over the new limits, with speed-dependent terms added and still by least squares. Predicting 2 s ahead it is off by 0.151 m, against 0.268 m for the naive model (the robots travel 1.24 m on average). The terms matter at the limit. For the command 3.0 m/s with 1.4 rad/s the robot does 2.48 m/s and 1.09 rad/s. The fit without the terms predicts 2.90 m/s and 1.29 rad/s, and the fit with them predicts 2.64 m/s and 1.20 rad/s.
- **Planner changes:** the robot may use the whole track width, with no cost for leaving the centre line, and the horizon is 1.0 s.

| Version | Lap time | Ground speed | Line taken |
|---|---|---|---|
| First version | 9.6 s | 1.64 m/s | Centre line, radius 2.5 m |
| Faster version (the video) | 5.5 to 5.6 s | 2.40 m/s | Inside edge, radius 2.14 m |

- **Where the gain comes from:** higher speed and a shorter line. With the new planner settings but the old command limits, a lap takes 9.0 s.
- **Reliability:** no fall in the video run or in three more runs of 120 s each. The robot stays on the track, at most 0.39 m from the centre line where the edge is at 0.40 m.
- **Fitted against naive model:** with the same limits, the naive model laps in 5.6 to 5.9 s and leaves the track (0.45 m from the centre line).
- **Why not faster still:** at 4.0 m/s the robot fell in 2 of 3 races. Limits of 3.5 m/s and 2.0 rad/s were not faster in a test with the earlier planner settings, and that range had 19 falls in the stress test. Going faster needs a policy trained on wider command ranges ([ideas.md](ideas.md), entry 5.5).
- **Video:** `logs/mppi/circle_race.mp4`. Log: `logs/mppi/circle_race.npz`.

*Demo 2: box push.* A 2 kg box, 0.5 × 0.5 × 0.4 m, is pushed through three goals in order. MPPI rolls out 384 command sequences in 384 parallel simulator worlds over a 2 s horizon, with no hand-written model of the box.

- **Result in the video:** all 3 goals reached, at 3.2, 8.0 and 11.6 s. The box came to rest 0.055 m from the last goal and stayed upright. The robot did not fall.
- **Repeatability:** eight other runs also reached every goal: one with a single goal, three seeds of a two-goal course, a different two-goal layout, and three more runs of the three-goal course. Times vary between runs: the second goal was reached after 6.4 to 11.0 s, and the third after 10.6 to 13.8 s.
- **Not real time:** each plan takes 0.77 s and there is one plan per 0.2 s of motion, so the demo runs about 4 times slower than real time. The real world is paused while planning.
- **Video:** `logs/mppi/box_push.mp4`. Log: `logs/mppi/box_push.npz`.

*What the videos show.* Both draw the MPPI rollouts on the floor. The sampled plans are colored by cost on one orange ramp, light for low cost and dark for high cost, and the chosen plan is aqua. A panel in the corner shows the time, the command and a legend. In the box push, thin lines are predicted robot paths and thick lines are predicted box paths. 64 of the samples are drawn; `--rollouts-shown` changes that.

Commands, run from the repository root:

```sh
uv run python -m mppi.fit_planar_model     # Once per checkpoint, about 30 s.
uv run python -m mppi.demo_circle_race     # About 30 s.
uv run python -m mppi.demo_box_push        # About 1 min.

uv run python -m mppi.sweep_commands        # Optional: what the policy can do, about 20 s.

# Variations.
uv run python -m mppi.demo_circle_race --model ideal --radius 3.0
uv run python -m mppi.demo_circle_race --facing-weight 0
uv run python -m mppi.demo_circle_race --no-video --duration 120
# The race inside the trained command range only (slower):
uv run python -m mppi.demo_circle_race --cmd-min -1.5 -1 -0.7 --cmd-max 2 1 0.7
uv run python -m mppi.demo_box_push --goals 3.5 -1.0 --seed 1
```

Each script prints many "solver iterations limit reached" warnings from MuJoCo Warp. They are harmless; add `2>&1 | grep "\[race\]"` (or `"\[push\]"`, `"\[fit\]"`) to see only the results.

### 2026-11-10

**Baseline training run (milestone 1).** Task `Mjlab-Velocity-Flat-Unitree-Go1`, PPO from rsl-rl, 4096 environments, 10,000 iterations, finished in 1 h 13 min with no errors.

| Iteration | Time | Reward | Episode length | Velocity error (xy / yaw) |
|---|---|---|---|---|
| 100 | 0:51 | 54.3 | 950 | 1.43 / 0.48 |
| 1000 | 7:43 | 92.2 | 1000 | 0.38 / 0.25 |
| 4950 | 36:43 | 94.4 | 1000 | 0.36 / 0.23 |
| 5050 | 37:27 | 83.5 | 992 | 0.49 / 0.27 |
| 9999 | 1:13:42 | 84.0 | 1000 | 0.44 / 0.28 |

- **It stops falling early.** Episodes last the full 1000 steps from about iteration 1000 on.
- **Most of the learning happens in the first 8 minutes.**
- **The dip at iteration 5000 is the curriculum, not a regression.** The commanded speeds widen there to −1.5…2.0 m/s forward and ±0.7 rad/s yaw.
- **Read the velocity errors as relative.** mjlab accumulates them per command period, so compare them between runs and don't read them as m/s.

Where the results are:

- **Run directory:** `logs/rsl_rl/go1_velocity/2026-11-10_17-04-19/`
- **Final checkpoint:** `model_9999.pt` in that directory, with one saved every 50 iterations.
- **Exported policy:** `2026-11-10_17-04-19.onnx`
- **Video of the final policy:** `videos/play/rl-video-step-0.mp4` (20 s, 1280×720)
- **Training videos:** 120 clips in `videos/train/`
- **W&B:** run `27yeeuu4` in the project `mjlab`

Commands, for reproducing it:

```sh
# Train. The grep drops MuJoCo Warp's solver-iteration warnings, which flood the log.
PYTHONUNBUFFERED=1 uv run train Mjlab-Velocity-Flat-Unitree-Go1 \
  --env.scene.num-envs 4096 --video True \
  --env.viewer.width 1280 --env.viewer.height 720 2>&1 \
  | grep --line-buffered -vE "^(solver|linesearch) iterations limit reached|OverflowType\.(LS_)?ITERATIONS" \
  | tee logs/go1_flat_train.log

# Record the final policy. It runs until interrupted, so stop it with Ctrl-C once
# the video is written.
uv run play Mjlab-Velocity-Flat-Unitree-Go1 \
  --checkpoint-file logs/rsl_rl/go1_velocity/2026-11-10_17-04-19/model_9999.pt \
  --num-envs 1 --video True --video-length 1000 \
  --video-width 1280 --video-height 720
```

Boolean flags need an explicit value in mjlab's command line: `--video True`, not a bare `--video`.
