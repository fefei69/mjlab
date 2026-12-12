# Ideas and open questions

Each entry has a status: `open` (under discussion), `adopted` (agreed, and reflected in [plan.md](plan.md)) or `dropped` (with the reason). The date is when the entry was raised.

The entries so far came out of two reviews on 2026-11-11, the plan checked against mjlab's code and the LLA-MPPI paper (see [related-work.md](related-work.md)), and the discussions that followed. Entries 3.2, 3.4, 3.5, 3.9 and 3.10 were adopted that day, when the two MPPI demos were built (see [progress.md](progress.md)). Everything else is still open.

## System overview

![System overview: an MPPI planner sends velocity commands to an RL tracking policy, which drives a simulated Go1. Both layers adapt online.](system.png)

*The system has two layers, and each adapts online in its own way. The planner re-fits a residual in its motion model from how the robot actually moved (entry 3.11). The policy adapts its gait through its observation history (entry 5.6). Solid boxes exist today, dashed boxes are planned, and orange marks the parts that adapt. Drawn on 2026-11-12.*

The picture is `system.png`, rendered from `system.svg`. When a planned part is built, move its box from the dashed group to the solid group in `system.svg`, then render the PNG again from the repository root:

```sh
google-chrome --headless=new --no-sandbox --hide-scrollbars \
  --force-device-scale-factor=2 --window-size=980,670 \
  --screenshot="$PWD/notes/system.png" "file://$PWD/notes/system.svg"
```

## 1. What makes the project interesting

### 1.1 Frame it as adaptation at two levels, with no predefined damage models

**Status:** `open` · 2026-11-11

The first thought was that our MPPI planner also adapts online. On its own that doesn't set us apart. LLA-MPPI's planner adapts online too, by switching to whichever simulator in its bank fits best, and Nagabandi et al. adapt a learned model online for MPC. Three narrower differences do hold:

- **Fitting instead of selecting.** LLA-MPPI picks one of K damage models written down in advance. We re-fit gains and offsets continuously, so nothing limits us to damages someone listed. Our held-out damages test exactly this, and LLA-MPPI never runs that test.
- **Two layers adapt, not one.** Our policy adapts implicitly through its observation history, and our planner adapts explicitly through least squares. LLA-MPPI has a single adapting layer.
- **Cost.** We solve a least-squares problem with a few parameters each step. They run K full physics simulators in parallel.

Proposed one-line framing: "adaptation at two levels, with no predefined damage models, tested on damages unseen in training."

### 1.2 Risk: the two adapting layers compete

**Status:** `open` · 2026-11-11

If the history policy compensates well, velocity tracking stays accurate after the damage, the fitted motion model stays near identity, and the adaptive planner shows no gain over a fixed one. The planner's adaptation only matters for what the policy cannot fix, such as a lower top speed or a steady drift to one side on three legs.

This is reasoning, not a measured result. Entries 2.2 to 2.4 are there to make the planner's contribution visible if it exists.

## 2. Experiments

### 2.1 The four controllers to compare

**Status:** `adopted` · 2026-11-12

Decided by cpw on 2026-11-12: a two-by-two comparison, where each controller switches one layer's adaptation on or off.

| | Planner with a fixed model | Planner that re-fits a residual online |
|---|---|---|
| **Policy without history** | 1. Baseline | 3. Residual only |
| **Policy with history** | 2. History only | 4. Ours |

cpw named three of the four: ours, the policy with history alone, and the residual with a policy without history. The fourth, with neither, is filled in here as the plain baseline. The rules that keep the comparison fair and the measures are in [tasks.md](tasks.md), section 3.

This replaces the rows assumed on 2026-11-11, which used a simple path follower for the first two.

### 2.2 One pair of rows must isolate the planner's adaptation

**Status:** `open` · 2026-11-11

Use the same policy in both rows, with the planner on a frozen motion model in one and on the online fit in the other. The two-by-two comparison in 2.1 contains this pair twice, once for each policy.

### 2.3 Include damages severe enough to bias tracking

**Status:** `open` · 2026-11-11

The planner needs something left to correct after the policy has adapted (see 1.2). Damages that cap the top speed or cause a steady sideways drift are the likely candidates.

### 2.4 Plot the fitted gains and offsets over time around the chop

**Status:** `open` · 2026-11-11

This is direct evidence that the planner's model changed in response to the damage, separate from the task metrics.

### 2.5 Add a whole-leg-disabled damage

**Status:** `open` · 2026-11-11

Turn off all three motors of one leg. This matches LLA-MPPI's "leg lock" test, where they succeed in 46 of 50 trials, so at least one of our results can sit beside theirs.

### 2.6 Borrow LLA-MPPI's evaluation protocol

**Status:** `open` · 2026-11-11

- 50 randomized trials per condition.
- Success rate and fall rate with 95% confidence intervals.
- Time to goal.
- Controller update time. Their whole-body planner takes 14–18 ms per update. A policy plus MPPI over three velocity commands should be much cheaper, which would be a fair selling point, but we haven't measured ours.

### 2.7 Row 1 should also train across damages

**Status:** `open` · 2026-11-11

The baseline run from 2026-11-10 is an undamaged policy without history. Row 1 should be trained across the same damages as row 2, so that history is the only difference between them.

### 2.8 Which change to test on

**Status:** `open` · 2026-11-12

Not decided: motor faults, a shortened leg, payload, friction, terrain, or several of them. The candidates, a proposal and the reasons are in [tasks.md](tasks.md), section 2. The proposal is to train and test on motor faults on one leg, to test on payload and friction without training on them, to keep the calf cut as a stretch goal, and to leave terrain out. Item S1 in the task list measures how much each candidate changes the robot's planar motion, so the choice can be made on data.

## 3. Planner

### 3.1 A gain and an offset can't be separated under a constant command

**Status:** `open` · 2026-11-11

With a nearly constant command, least squares over the last second can't tell a gain from an offset, because both explain the same velocity error. Two options:

- Regularize the fit toward the previous estimate.
- Fit only the offset when the command barely changes.

This is reasoning, not something we have tested.

### 3.2 The planner command term needs the stock behavior turned off

**Status:** `adopted` · 2026-11-11

Built in `mppi/tracker.py`. It keeps mjlab's command term, switches off resampling, heading, standing and forward-only modes, and writes the command tensor directly. It also recomputes the observation after writing a command, so the policy acts on a new command in the same step, without the 20 ms delay described below.

mjlab's stock velocity command puts 30% of environments in heading mode and 10% in standing mode, and resamples every 3–8 s. For the planner, turn those off or subclass the term, then write the command tensor directly.

The policy acts on a new command one step (20 ms) later, because observations are computed at the end of each step. Checked against the code.

### 3.3 Optional: a simulator bank as a damage identifier

**Status:** `open` · 2026-11-11

LLA-MPPI's model selection would fit mjlab: a second simulation with K parallel worlds, one damage hypothesis each. Each step, write the measured state into every world, apply the same joint targets, step once, and compare the predictions with what the robot did.

- **What it gives:** an explicit damage estimate (which leg, how much) to compare with what our policy infers implicitly.
- **What it doesn't give:** the planar motion model our MPPI uses. To drive the planner we would still need a planar model per hypothesis, for example fitted offline from the policy's rollouts with that damage.
- **Starting values from the paper:** a window of 10 steps, a switching margin of 0.5, 3 wins in a row, errors measured on joint positions. Their ablation found the error is U-shaped in window length, best around 20–25 steps.

Use this only as a model-selection component. Their full controller is not a practical baseline: the code isn't released, they use a Go2, and reimplementing whole-body MPPI would be a project of its own.

### 3.4 Build the planner on a racing task first, not box pushing

**Status:** `adopted` · 2026-11-11, with a change: both were built

Decision: build two demos on the undamaged policy, a race around a circle and a box push, with MPPI planning velocity commands and the RL policy tracking them. Both exist and work; results are in [progress.md](progress.md). The reasoning below is kept as written before the demos. Two of its untested points are now measured:

- **Fast-changing commands are fine.** With commands changing every 0.2 to 3 s, none of 512 robots fell in 60 s.
- **The response lag is real.** The fitted model has a time constant of about 0.3 s for linear velocity and 0.1 s for yaw rate. Including it halves the prediction error.

The question: as a first step, run MPPI over velocity commands with the already-trained baseline policy as the tracker, on either box pushing or racing.

Claude's recommendation is to do it, and to pick racing, meaning a timed lap around a track of waypoints.

- **Racing reuses everything.** MPPI's model is the planar motion model the plan already needs. The command term, the least-squares fit and the evaluation all carry over to the damage experiments. The only new asset is a track.
- **Racing gives the planner's model something to do before any damage.** Near top speed and in tight turns the policy can't deliver what is commanded, so the fitted gains and offsets move away from identity. That eases the risk in 1.2. After damage the limits drop and the planner has to slow down for corners, which makes a clear demo.
- **Box pushing can't use the planar model.** MPPI has to predict the box's motion under contact. The practical way is to roll out in the simulator itself (entry 3.5). That makes box pushing feasible, but it skips the fitted model, which is the project's own contribution. The baseline policy was also never trained with sustained contact, only with brief velocity pushes. Simulator rollouts would at least let MPPI see when the policy stumbles.

Things to watch with the baseline policy:

- **Stay inside the trained command ranges:** forward −1.5 to 2.0 m/s, sideways ±1.0 m/s, yaw ±0.7 rad/s. Checked in the config.
- **Smooth the commands.** In training a command changed only every 3–8 s. MPPI re-plans at 10–20 Hz, so penalize command changes or sample smooth noise. How the policy reacts to fast-changing commands is untested.
- **The model probably needs a response lag.** The robot's velocity doesn't jump to the command. A gain and an offset alone ignore that, and racing is where it matters most. This is reasoning, not a measurement.
- **A cheap first experiment:** drive the baseline policy with step and sweep commands, log commanded against achieved velocity, and see how well a planar model predicts 1–2 s ahead. That tests the plan's "planar model is too simple" risk before any MPPI code is written.

### 3.5 Simulator rollouts as MPPI's model

**Status:** `adopted` · 2026-11-11, for the box-push demo

Instead of a planar model, MPPI can roll out in the simulator: each sample is one parallel world, with the policy running inside it. This needs no hand-written model, so it works for tasks with contact such as box pushing.

- **What it takes in mjlab:** a second environment used only for planning. Before each plan, copy the real world's state into every planning world: the robot's root and joint state, the box's state, and the policy's last action, which is one of its observations. Built in `mppi/tracker.py` and measured: after a copy, a planning world stays within 1e-5 of the real one for 2 s.
- **A trap in the copy:** mjlab caches the last observation. After copying state, the observation must be recomputed, or the policy acts on stale data and the planning worlds diverge within one step.
- **Speed (measured):** a plan with 384 worlds and a 2 s horizon, which is 100 policy steps, takes 0.77 s. The steps run one after another, so the horizon sets the cost more than the number of worlds. With one plan per 0.2 s of motion, the demo runs about 4 times slower than real time. That is fine in simulation, because the real world is frozen while planning.
- **The planner's adapting part drops out.** The plan's adaptation is the least-squares fit of the planar model. Simulator rollouts don't use the planar model, and the planning worlds have the same physics as the real one, so there is no mismatch to fit. After damage, the planning worlds must be told the damage, which makes this the plan's optional oracle planner. If the damage has to be identified instead, it becomes LLA-MPPI's approach (entry 3.3).
- **Two ways to put adaptation back here, if we want it.** Both are reasoning, untested.
  - Fit the simulator's own parameters online, such as the box's mass or the damage. This is not a linear least-squares problem, and it is the ground LLA-MPPI already covers.
  - Keep the planning worlds nominal and fit a small correction to their predicted base motion by least squares. This stays cheap, but the correction is applied after the rollout, so it is not consistent with contacts such as the box.
- **Shared code:** write MPPI once with a swappable rollout function. The sampling and weighting are the same for the simulator rollout and for the planar model, so neither is wasted work.

### 3.6 Test the planner's adaptation early with simple dynamics shifts

**Status:** `open` · 2026-11-11

The least-squares fit can be exercised with the baseline policy, before the chop event or any retraining exists. Use the planar model on a path or racing task, and apply a shift mid-run that mjlab can already make per world: add payload mass, lower the ground friction, or scale down one leg's PD gains. The policy's tracking should degrade and the fitted gains and offsets should move.

This shows early whether the planner's adaptation works at all, and how quickly it reacts. That mjlab can vary these three per world was checked in the code. The experiment itself is untested.

### 3.7 Race on a track with straights and direction changes, not a circle

**Status:** `open` · 2026-11-11

The circle demo showed two limits of a circle as a test (measured, see [progress.md](progress.md)):

- **The lap time was set by the command limits, not by the planner.** In the first version MPPI was limited to the trained range, 0.7 rad/s of yaw, which fixed the lap at about 9.5 s. This entry first called that the policy's limit. That was wrong: the policy turns at up to about 1.9 rad/s when asked (entry 3.9).
- **A circle mostly hides the value of the fitted model.** In steady state the commands are constant, so the response lag doesn't matter. Inside the trained range, the fitted model and the naive one reached the same speed, and the fitted one only stayed closer to the centre line (4 cm against 11 cm). At the wider limits the difference is larger: the naive model is slower and leaves the track.

A figure-eight or a slalom has direction changes, where the lag matters, and straights, where the speed limit matters. It would be a better test for the planner, and later for the online re-fit.

### 3.8 The planner runs sideways when allowed

**Status:** `open` · 2026-11-11

With no cost on heading, MPPI ran the circle at 43 degrees to the track, using the policy's sideways velocity. It was no faster on the circle (same lap time). The demo penalizes it for a nose-first racing line. Worth remembering for the damage experiments: after a chop, moving sideways or at an angle may be the better gait, so a heading cost could hide a useful adaptation.

### 3.9 Take MPPI's command limits from what the policy can do, not from its training ranges

**Status:** `adopted` · 2026-11-11, for the circle race

The policy tracks commands far outside the ranges it was trained on: yaw up to about 1.9 rad/s against 0.7 trained, and forward speed up to about 2.8 m/s against 2.0 trained. Measured with `mppi/sweep_commands.py`. Widening MPPI's limits to forward 3.0 m/s and yaw 1.5 rad/s cut the lap time from 9.6 s to 5.5 s with no falls. Above that the robot starts to fall. Numbers are in [progress.md](progress.md).

This matters for the damage experiments. A damaged robot can do less, so limits that were safe before the chop may make it fall afterwards. The planner then needs limits that shrink with the damage, either from a sweep per damage or from the online fit.

### 3.10 Speed-dependent terms in the planar model

**Status:** `adopted` · 2026-11-11

The plan lists "add speed-dependent terms" as the fallback if the planar model is too simple. They are now in: nine products of each command with the size of each command, fitted in the same least-squares solve.

- **On average they change little:** the error 2 s ahead drops from 0.158 m to 0.151 m.
- **At the limit they matter:** for a command of 3.0 m/s with 1.4 rad/s, the linear fit overstates the yaw rate by 0.20 rad/s and the fit with the terms by 0.11 rad/s.
- **In the race they make the planner consistent:** with the terms, all six planner settings tried lapped in 5.5 to 5.6 s. Without them, one of the six settled into a slower sideways gait at 6.1 s.

Even with the terms the model is still optimistic at the limit. Terms that depend on the current velocity, not only the command, are a possible next step.

### 3.11 How the planner would adapt online

**Status:** `adopted` · raised 2026-11-12, design agreed and first step built 2026-11-20

The residual model and its online fit exist and pass their tests on made-up data (see "First step" at the end of this entry). They are not in the planner's loop yet, so in the demos the planar model is still fitted once, offline, and stays fixed during a run. The paragraphs below are kept as written at the time, and later ones revise earlier ones.

The MPPI algorithm itself would not change. Only the model it plans with would: its parameters would be re-fitted during the run from the robot's own recent motion. Each plan step already produces one sample for that fit, namely the velocity over the last step, the command that was sent, and the velocity that resulted. The steps would be:

1. Keep the samples from the last second or so.
2. Re-solve the least-squares fit on them, every plan step. It is a tiny problem.
3. Hand the new parameters to MPPI's rollouts for the next plan.

Proposed form, raised on 2026-11-12: a residual model. The offline model stays fixed as the nominal model, and only a small correction on top of it is re-fitted online:

  v_next = nominal(v, u) + residual(v, u)

- **What is fitted:** the nominal model's recent prediction errors, so the target is "what the robot did minus what the nominal model said". With no damage the errors are near zero and so is the residual.
- **Size of the residual:** start with a gain and an offset per axis (6 numbers), as in the plan. A fuller linear residual in the velocity and command is the next step up.
- **How it is fitted:** least squares that forgets old samples gradually and is pulled toward zero. The pull toward zero means the residual only moves when the data shows something, which also covers the cases of too little data and constant commands below.
- **What it gives for free:** the size of the residual is a damage signal. It can be plotted around the chop (entry 2.4).
- **Its limit:** the residual is fitted on what the robot is doing now, so it is only reliable near the current commands. MPPI could plan toward commands where it is wrong. Keeping the residual small in parameter count limits this.

This is close in shape to DATT in the plan's references, which pairs an RL policy with an online adaptive estimator. A residual only on the planar motion should be enough here, because the policy absorbs the change in how the legs must move. LLA-MPPI's disturbance-observer baseline failed on leg lock (0 of 50), but there the residual had to explain whole-body dynamics with no adapting policy underneath.

Three problems to design around, none tested yet:

- **Too little data.** One second is 10 samples, and the full model has 16 parameters per velocity component. Fit only a few parameters online, such as a gain and an offset per axis on top of the offline model, which is what the plan says. Alternatively, pull the fit toward the offline model so that the data only changes what it actually shows.
- **Constant commands** (entry 3.1). With no variation in the command, a gain and an offset cannot be told apart. Pulling toward the offline model handles this too: what the data does not show stays at its old value.
- **Speed against noise.** The gait makes the measured velocity oscillate, so a very short window fits noise. A window of about a second, or a fit that forgets old samples gradually, is the trade-off.

What it should look like at a chop: the model's predictions suddenly miss, and within about a second the fitted gain drops and an offset appears, for example a steady drift to one side. MPPI's predicted paths then bend the way the damaged robot really moves, so it steers against the drift and slows for turns.

The command limits are a separate problem (entry 3.9). A lower gain tells MPPI the robot is slower, but not that a command has become unsafe.

Entry 3.6 describes how to test this before the chop event exists.

Development plan, agreed with cpw on 2026-11-20. cpw owns this part and develops it on a small set of changes of their own, without waiting for the final set.

Choose the changes by their effect on planar motion, so that each thing the residual must do is exercised:

| Effect on planar motion | Example change | What the residual should do |
|---|---|---|
| The robot delivers less of what is commanded | All motors weaker, or a backward drag on the trunk | Lower its gain |
| The robot drifts steadily | One leg's motor weak, or a sideways pull on the trunk | Grow an offset |
| Nothing visible in planar motion | A small friction change at low speed | Stay near zero |

The third row checks that the residual does not react to noise. Undoing a change mid-run checks that it adapts back.

Order of work:

1. **Made-up data.** Change a gain or an offset of the nominal model by a known amount, add noise, and check that the fit recovers it and how fast. Only here is the true answer known.
2. **A steady force on the trunk** in the simulator. mjlab can apply an external force to a body, so this needs no new environment code. Tried on 2026-11-20, see "Second step" below.
3. **Motor faults,** once item S2 in [tasks.md](tasks.md) provides them, so there is one implementation of the changes and not two.

Keep the development set apart from the test set. A few numbers get tuned on these changes: how fast the fit forgets, how strongly it is pulled toward zero, and which parameters it fits. Tuning them on the changes used in the final comparison would give this controller an unfair advantage over the other three, so the held-out set from item S4 stays unseen during development.

The residual is fitted during the run and not trained, so this is a development set of changes, not domain randomization in the training sense.

Design agreed with cpw on 2026-11-20: follow Neural-Fly ([related-work.md](related-work.md)), with hand-chosen features as the baseline row.

Neural-Fly writes the residual as learned features times a few coefficients, `residual = Φ(v, u) · a`. A small network Φ is trained offline and then frozen. Only the coefficients `a` are fitted during the run. In the paper Φ has 4 outputs shared by the three force axes, so 12 coefficients adapt online, the same count as our larger hand-chosen option.

What this would change for us:

- **The online fit stays the same kind of thing.** The paper's update is a Kalman filter on `a` with a leak toward zero. Per plan step, with `e` the nominal model's error, and without the paper's extra tracking-error term, which needs a tracking controller that we do not have at this level:

  ```
  a⁻ = (1 − λ dt) a                      # leak toward zero
  P⁻ = (1 − λ dt)² P + Q dt              # stay ready to change
  K  = P⁻ Φᵀ (Φ P⁻ Φᵀ + R dt)⁻¹
  a  = a⁻ − K (Φ a⁻ − e)                 # correct by the prediction error
  P  = (I − K Φ) P⁻ (I − K Φ)ᵀ + K R dt Kᵀ
  ```

  The three knobs are the leak `λ`, how fast `a` may move `Q`, and the measurement noise `R`. This replaces the running-sums form sketched earlier and does the same job. The paper proves convergence without requiring varied inputs, which is our constant-commands problem.
- **A new offline stage.** Φ is trained on motion data from several different changes, so that for each change a least-squares `a` explains that change's errors. The paper used six wind conditions and 12 minutes of flight. It also trains a second network against Φ, to keep information about the condition out of the features. We would start without that.
- **The sentence above no longer holds.** The features would be trained on changes, so the planner gets a training set of changes too, and its held-out set must stay unseen for the same reason as the policy's.
- **Data needs the robot to stay up.** The data comes from the robot walking under each change, so it needs a policy that does not fall under them, and it must be collected again for each policy, because the planar motion depends on the policy underneath.
- **It gives us our ablation.** The paper compares its learned features against a constant feature, which is a disturbance observer, and the learned ones win. Ours would be three rows: offset only, hand-chosen features (command and constant), learned features.

The first step is unchanged: build the online update with the features as a replaceable part, and test it on made-up data with the hand-chosen features. Learned features come after there is data from real changes.

How sure: the update equations were read from the paper's supplement. The network sizes and the details of the offline training come from a summary of its methods section and have not been checked against the text.

**First step, built on 2026-11-20.** The code is `mppi/residual_model.py`, the made-up-data check is `mppi/residual_check.py`, and the tests are in `mppi/tests/`. Everything below was measured on made-up data unless it says otherwise: the fitted planar model plus a change we chose, plus noise shaped like the gait's. The simulator results are under "Second step" below.

What was built:

- **The update above, with the features as a replaceable part.** Three hand-chosen feature sets exist: an offset per axis (3 coefficients, a disturbance observer), a gain and an offset per axis (6), and every axis responding to all three commands plus an offset (12).
- **Two scalings that were not in the earlier sketch.** The features see the velocity and command divided by the command range. The residual is expressed in units of the nominal model's usual error on the healthy robot, per axis (0.10 m/s, 0.06 m/s, 0.06 rad/s, from the fit's report). With both, one setting suits every axis, and the 12-coefficient set follows noise about half as much as without them.
- **Two knobs.** `drift_std` (default 0.6) sets the speed: higher reacts faster and follows noise more. `leak` (default 0.1 per second) returns coefficients to zero when the data says nothing about them.

What was found:

| Finding | Numbers |
|---|---|
| It reacts in about two seconds, not one | With the 12 coefficients it removes 51 to 64% of the new model error in the first second after a change and 72 to 89% in the second. Raising `drift_std` to 0.9 gains 6 points in the first second and costs a third more jitter. |
| It returns to zero when the change is undone | The residual after the undo is the same size as before the change: about 0.25 of the usual error. |
| The leak is needed when commands hardly vary | Five healthy minutes of race-like commands with no leak: the coefficient uncertainty keeps growing (7.4 and rising) and the residual predicted at standstill wanders to 0.52 usual errors. With the default leak: 1.1 and 0.20. |
| Which features are needed depends on the change | Under varied commands, the offset alone removes 41% of a "weaker" change in the long run, against 78% for gain and offset. Only the 12 coefficients follow a veer that grows with speed: 74%, against 53% and 48%. |
| Under race commands the feature sets are equal | All three remove 85 to 92%, because the commands hardly vary and an offset explains everything. Simpler is then slightly better. |
| The healthy residual is not zero on the real robot | On the recorded healthy race the nominal model is off by -0.5, -0.6 and -1.0 usual errors on average (forward, sideways, yaw), because the race sits at the edge of the range the model was fitted on. The residual learns exactly that. So the residual's size is a damage signal only against its healthy level. |
| Most of the remaining error is the gait | On that recorded race the residual lowers the one-step error only from 1.25 to 1.09 usual errors. The error is strongly periodic: its correlation with itself reaches plus or minus 0.7 at delays of 0.2 to 0.5 s. These features cannot predict that. The made-up noise copies it roughly, as 70% of the variance in one wave with a period of 1/3 s. |

Open after this step:

- **Is two seconds fast enough?** It was in the one case tried so far, the pull under "Second step" below, which is an easy one. If it turns out not to be, the gait wave is the thing to remove first, for example by averaging the velocity over one gait period before fitting. Not tried.
- **A held command hides the gain.** While a command is held, only the correction at that command is learned. The split between gain and offset arrives when the command next changes. This is the limit noted above, now measured: in the constant-command test the correction at standstill is 2.1 usual errors where the truth is 3.4.
- **The made-up noise is white plus one wave.** The real gait's error may depend on speed. The recorded race is the only real data used so far, and it is healthy and at one operating point.

**Second step, tried on 2026-11-20: a steady pull on the trunk, with the residual in the race loop.** The race demo gained two options: `--pull` applies a steady horizontal force to the trunk that turns with the robot, and `--residual` lets MPPI plan with the corrected model, updated at every plan step. The test is the circle race (radius 2.5 m, track 0.4 m to each side), healthy for 8 s, then a 30 N pull to the robot's right, which is outward. Ten runs of 30 s per row. Runs with the same seed differ, so the rows are counts over runs, not single results.

| Planner's model | Falls | Time off the track during the pull | Where it settles | Progress along the track, 15 to 30 s |
|---|---|---|---|---|
| Fixed (no correction) | 0 of 10 | 90% (87 to 92%) | 0.54 m outside the centre line, so 0.14 m off the track | 1.64 m/s |
| Offset per axis (3 coefficients) | 0 of 10 | 0% (0 to 4%) | 0.32 m outside, on the track | 1.73 m/s |
| Gain and offset per axis (6) | 0 of 10 | 0% (0 to 3%) | 0.31 m outside, on the track | 1.73 m/s |
| All commands and offset (12) | 2 of 10 | 0% (0 to 20%) in the runs that stayed up | Near the centre line | 2.00 m/s in the runs that stayed up |

What this shows:

- **The correction does its job at the task level.** With the fixed model the robot is pulled off the track and stays off, while its plans keep pointing back inside. With any of the three feature sets it settles inside the track.
- **The planner's model is less wrong, but not back to healthy.** One-step error in forward and sideways velocity: 0.17 m/s healthy, 0.38 m/s under the pull with the fixed model, 0.25 m/s with the correction.
- **The 12 coefficients make the planner jerk when the pull starts, and the robot can fall.** In the two seconds after the pull starts the planner brakes from 3 m/s to under 1 m/s and swings its commands across their range: the command changes by 0.92 per plan step, against 0.14 with the fixed model and 0.16 with the offset alone. Both falls came 1.6 to 1.8 s after the pull started. A third fall, in a run made for the video, came 7 s after the pull started: the robot never settled, moving at about 1 m/s and swinging between 0.2 and 0.8 m outside the centre line until it fell. So the trouble is not always over after two seconds.
- **The likely cause is the limit in entry 3.1.** While the commands are held, a steady pull and a drift that grows with forward speed look the same, so the 12 coefficients blame part of the pull on the forward command and the planner brakes. This is a reading of the logs, not proven. One scratch test supports it: with the gain features weighted at a third of the offset's, 0 of 10 runs fell, the robot was off the track 0% of the time (0 to 15%), and progress was 1.83 m/s. That variant is not in the code.
- **Two seconds was fast enough here, in an easy case.** The robot starts on the inside edge, so it has 0.75 m of room before it leaves the track, and it drifts outward for about three seconds before settling.
- **The correction costs something on the healthy robot.** With the offset alone the commands change three times as much per step before the pull (0.43 against 0.14) and the robot is over the inside edge 28% of the time, by up to 6 cm. The fixed model stays just inside. With the 12 coefficients the healthy robot runs nearer the centre line and laps in 5.8 to 5.9 s against 5.5 to 5.6 s (one run each, no pull).

Open after this step:

- **Which feature set is the method's default.** The offset alone is safe and is the disturbance-observer baseline. The 12 coefficients track better once settled and are unsafe in the transient. A slower prior on the gains, as in the scratch test, is the obvious thing to build and test next. Built and tested on 2026-11-23, see the third step below.
- **Only one pull was tested in depth.** Single runs with a 20 N pull to the right, a 30 N pull to the left and a 30 N drag backward went the same way, but one run each is not evidence.
- **The pull is not leg damage.** It is a steady offset, which is the case an offset feature fits exactly. Motor faults (step 3) are where richer features should matter.

**Third step, 2026-11-23: gains drift slower than offsets.** `ResidualCfg.gain_drift_ratio` (default 1/3) lets gain coefficients drift at a third of `drift_std`, offsets at the full rate. Gains are found automatically: the coefficients whose features are zero at rest. While the commands are held, a steady push can be explained by an offset or by a gain on the forward command; with equal rates the filter split it, and the planner braked to shrink a drift that does not depend on speed. Now such an error goes to the offset first. Same pull test, ten runs per row:

| Planner's model | Falls | Off the track during the pull | Off the track before the pull | Progress 15 to 30 s | Command change, first 2 s of the pull |
|---|---|---|---|---|---|
| Gain and offset (6), equal rates | 0 of 10 | 0% (0 to 3%) | 20 to 29% | 1.74 m/s | 0.58 |
| Gain and offset (6), slow gains | 0 of 10 | 0% (0 to 3%) | 26 to 31% | 1.75 m/s | 0.34 |
| All commands and offset (12), equal rates | 2 of 10 | 0% (0 to 20%), runs that stayed up | 0 to 8% | 2.01 m/s, runs that stayed up | 1.05 |
| All commands and offset (12), slow gains | 0 of 10 | 0% (0 to 2%) | 11 to 24% | 1.83 m/s | 0.52 |
| Offset only (3), for reference | 0 of 10 | 0% (0 to 4%) | 24 to 30% | 1.74 m/s | 0.17 |

"Command change" is the summed absolute change of the three commands per plan step, averaged over the first 2 s of the pull. The fixed model gives 0.14.

- The 12 coefficients no longer fall, and their transient is half as jerky. They now beat the offset alone on this test: same safety, faster, and less time over the inside edge before the pull.
- The cost: the healthy 12-coefficient robot is over the inside edge 11 to 24% of the time before the pull, against 0 to 8% with equal rates.
- On made-up data (`residual_check`), gain-type changes are learned more slowly with varied commands: the share of the error removed after two seconds drops from 75% to 62% for "weak" and from 74% to 64% for "veer". Two unit tests were loosened for this, and one was added (`test_steady_push_goes_to_the_offsets`).
- Proposed default: 12 coefficients with slow gains, to be confirmed on motor faults, where gain changes are expected.

**Fourth step, 2026-11-23: first motor faults.** `--fault JOINTS --fault-torque X --fault-gain Y` scales one or more motors' torque limit and PD gains from `--change-at` (8 s) on, through `Tracker.weaken_joints`. Fixed model, single runs: the front right knee at 30% torque, or the whole front right leg at 30%, changes almost nothing (model error 0.17 to 0.19 m/s). The knee at 10% falls within 1.2 s. Then three runs per row, front right leg:

| Fault | Planner's model | Falls | Progress after the fault | Off the track after | Model error after |
|---|---|---|---|---|---|
| Thigh motor dead (torque and gains 0) | Fixed | 2 of 3 (at 9.3, 9.4 s) | 1.28 m/s | 0% | 0.66 m/s |
| | Offset (3) | 2 of 3 (9.0, 9.7 s) | 0.40 m/s | 23% | 0.37 m/s |
| | 12 coefficients | 2 of 3 (14.8, 25.3 s) | 0.15 m/s | 2% | 0.28 m/s |
| Knee at 15% torque | Fixed | 1 of 3 (9.0 s) | 0.60 m/s | 1% | 0.51 m/s |
| | Offset (3) | 3 of 3 (8.9 to 10.3 s) | 1.53 m/s | 21% | 0.33 m/s |
| | 12 coefficients | 3 of 3 (9.9 to 19.2 s) | 0.65 m/s | 0% | 0.31 m/s |
| Knee at 20% torque | Fixed | 2 of 3 (15.0, 15.3 s) | 1.70 m/s | 3% | 0.33 m/s |
| | Offset (3) | 2 of 3 (11.0, 13.3 s) | 1.64 m/s | 26% | 0.28 m/s |
| | 12 coefficients | 3 of 3 (14.3 to 24.3 s) | 1.92 m/s | 5% | 0.20 m/s |

Progress is averaged up to the fall where there is one.

- **The residual makes the model less wrong, but does not stop falls.** Model error drops by 40 to 60% with the 12 coefficients, and falls sometimes come later, but most runs fall with every model. With this policy the faults that change the planar motion are the ones that break the gait, and no velocity plan repairs a gait.
- **The offset alone is worse than the fixed model here:** off the track 21 to 26% of the time after the fault. A fault is not a steady push.
- **A confound:** MPPI may command up to 3 m/s, above the 2 m/s the policy was trained on. Falls may come from fast commands on a weak leg rather than from the fault alone. Running inside the trained range (`--cmd-max 2 1 0.7`) would separate the two, and is the question of R3 (command limits after a change).
- Three runs per row is a first look, not evidence.

**Fifth step, 2026-11-23: the same faults inside the trained command range** (`--cmd-min -1.5 -1 -0.7 --cmd-max 2 1 0.7`, so at most 2 m/s and 0.7 rad/s; on this circle that caps the speed along the track at about 1.75 m/s). Three runs per row:

| Fault | Planner's model | Falls | Progress after the fault | Off the track after | Model error after |
|---|---|---|---|---|---|
| None (healthy) | Fixed | 0 of 3 | 1.74 m/s | 1% | 0.23 m/s |
| Thigh motor dead | Fixed | 3 of 3 | 0.80 m/s | 9% | 0.48 m/s |
| | Offset (3) | 3 of 3 | 1.08 m/s | 14% | 0.37 m/s |
| | 12 coefficients | 2 of 3 | 0.31 m/s | 54% | 0.26 m/s |
| Knee at 15% torque | Fixed | 1 of 3 | 0.76 m/s | 7% | 0.30 m/s |
| | Offset (3) | 1 of 3 | 0.95 m/s | 5% | 0.24 m/s |
| | 12 coefficients | 1 of 3 | 0.79 m/s | 1% | 0.22 m/s |
| Knee at 20% torque | Fixed | 0 of 3 | 1.16 m/s | 1% | 0.22 m/s |
| | Offset (3) | 0 of 3 | 1.04 m/s | 2% | 0.27 m/s |
| | 12 coefficients | 0 of 3 | 1.16 m/s | 0% | 0.16 m/s |

- **Speed caused most of the falls in the fourth step.** With the knee at 20%, every run now survives, against 7 of 9 falling at up to 3 m/s. So command limits after a change (R3) matter.
- **Where the robot survives, the fault hardly changes its planar motion.** With the knee at 20% the fixed model's error is 0.22 m/s, the same as on the healthy robot (0.23 m/s). The robot is slower because MPPI asks for less, not because the model is wrong, so the residual has little to fix: same progress, off the track 0% against 1%.
- **Where the planar motion changes a lot, the gait breaks.** A dead thigh motor falls with every model, and the 12-coefficient residual leaves the track 54% of the time.
- **So the residual's real test needs a policy trained on faults (P1, P2).** A policy that survives a dead motor will walk differently, slower or veering, and that is the change the planner's model has to follow. With the current policy there is no fault that both keeps the robot up and changes its planar motion much.

**Sixth step, 2026-11-24: lower the command limits once a joint is flagged (R3).** The per-joint fault score from entry 5.7 watches the real robot. When any joint crosses its threshold, MPPI's limits drop from the fast range (3 m/s, 1.5 rad/s) to the trained range (2 m/s, 0.7 rad/s) for the rest of the run (`demo_circle_race --fault-limits`). Compared with always fast and always slow, baseline policy, fixed planar model, fault at 8 s, three runs per row (five for the healthy fast and slow rows):

| Fault | Always fast | Always slow | Slow once flagged |
|---|---|---|---|
| None | 0 falls, 2.78 m/s | 0 falls, 1.74 m/s | 0 falls, 2.79 m/s, no alarm |
| Knee at 15% | 2 of 3 fall | 0 of 3, 1.12 m/s after | 0 of 3, 1.06 m/s after |
| Knee at 20% | 1 of 3 | 0 of 3, 1.11 m/s | 0 of 3, 1.22 m/s |
| Rear knee at 10% | 3 of 3, off the track 53% | 0 of 3, 1.46 m/s | 0 of 3, 1.47 m/s |
| Knee dead | 3 of 3 | 1 of 3 | 3 of 3 |
| Thigh dead | 1 of 3 | 3 of 3 | 2 of 3 |

- **Every fault was flagged 0.2 to 0.5 s after it started, always on the right joint, and no healthy run raised an alarm.**
- **For a weak motor the rule gets the best of both:** full speed while healthy, and as safe as the slow limits after the fault (no falls in 9 runs, against 6 of 9 when always fast).
- **For a dead motor no limit helps the baseline policy.** It falls at any speed; that needs a policy trained on faults.
- **Open:** the rule is one switch. A rule that scales the limits with the score, or that brakes harder right after the alarm, is untested.

**Seventh step, 2026-11-24: features learned offline** (`mppi/learn_features.py`, as in Neural-Fly). 1024 robots, each under one condition for 40 s (20% healthy, 50% one weak motor at 0 to 50% torque, 30% a steady pull of 10 to 40 N in a random direction), random commands in the trained range. A small network F(v, u) with 6 coefficients is trained so that coefficients fitted by ridge regression on 3 s of a robot's data predict its next 3 s. Then the online filter runs over held-out robots, and over robots with the held-out joint (front left knee), and its one-step error is compared, in m/s and rad/s, forward, sideways, yaw:

| Policy, test set | Nominal only | Hand, offset (3) | Hand, 12 coefficients | Learned (6) |
|---|---|---|---|---|
| Baseline, held-out robots | 0.114, 0.090, 0.093 | 0.112, 0.071, 0.086 | 0.113, 0.071, 0.086 | 0.102, 0.069, 0.085 |
| Baseline, held-out joint | 0.104, 0.063, 0.126 | 0.104, 0.064, 0.118 | 0.104, 0.065, 0.117 | 0.098, 0.063, 0.116 |
| P1, held-out robots | 0.084, 0.079, 0.080 | 0.079, 0.053, 0.071 | 0.080, 0.054, 0.071 | 0.074, 0.052, 0.066 |
| P1, held-out joint | 0.103, 0.079, 0.211 | 0.100, 0.075, 0.204 | 0.099, 0.075, 0.204 | 0.103, 0.076, 0.218 |
| P2, held-out robots | 0.082, 0.073, 0.079 | 0.078, 0.050, 0.068 | 0.079, 0.051, 0.068 | 0.072, 0.049, 0.063 |
| P2, held-out joint | 0.078, 0.059, 0.105 | 0.073, 0.049, 0.100 | 0.072, 0.048, 0.100 | 0.074, 0.051, 0.101 |

- **The learned features are a little better than the hand-chosen ones on conditions like those they were trained on,** forward and yaw by 5 to 10%, for every policy. Most of the remaining error is the gait's own wobble, which no residual removes.
- **On the held-out joint they are no better,** and for P1 slightly worse in yaw. Six coefficients learned from faults on other joints do not cover the front left knee; the hand-chosen offsets do as well or better. More conditions in training, or more coefficients, may fix that.
- The baseline rows use commands up to 2 m/s; P1 and P2 rows up to 1 m/s, their trained range (see "Eighth step").
- **The three hand-chosen sets are equal on this data.** With commands held for 0.2 to 3 s, the extra gains add nothing a one-step fit can use.

**Eighth step, 2026-11-24: first fault-trained policies (preliminary).** P1 (no history), P2 (0.5 s of history) and a third policy that sees the per-joint fault score (entry 5.7), each trained 3,000 iterations on mid-episode motor faults (`mdp.motor_fault`, front left knee held out). Stopped early for time: the command curriculum widens only at 5,000 iterations, so all three are trained up to 1 m/s and 0.5 rad/s.

*Do they cope with a dead motor?* 128 robots each, random commands up to 1 m/s held 3 s, the motor dies at 2 s; share that tip past 60° within the next 8 s:

| Motor | Baseline | P1 | P2 (history) | P1 setup + fault score |
|---|---|---|---|---|
| Front right knee dead | 82% | 34% | 16% | 31% |
| Front right thigh dead | 62% | 5% | 3% | 6% |
| Front right hip dead | 93% | 72% | 36% | 31% |
| Front right knee at 20% | 0% | 0% | 0% | 0% |

- **Training on faults works, and history helps on top.** P2 falls half as often as P1 after a dead knee or hip. Whether P2 adapts or is just more robust is for P3 to show.
- **The fault score helps less than history.** It halves P1's falls after a dead hip but does not help with a dead knee.

*The race.* Circle, fault at 8 s, three runs per cell, every policy with a fixed planar model ("off") or the 12-coefficient residual ("command"). At up to 1 m/s and 0.5 rad/s every policy falls after a dead knee or thigh in nearly every run: the race keeps the robot at the edge of its range, which is harder than training. At a gentler cap (0.6 m/s, 0.3 rad/s):

| Fault | Policy | Falls, fixed / residual | Progress after, fixed / residual | Off the track after | Model error after |
|---|---|---|---|---|---|
| Thigh dead | P1 | 0 / 0 of 3 | 0.48 / 0.58 m/s | 22% / 19% | 0.21 / 0.19 m/s |
| | P2 | 0 / 0 of 3 | 0.76 / 0.75 m/s | 0% / 14% | 0.09 / 0.09 m/s |
| Knee dead | P1 | 3 / 3 of 3 | | | |
| | P2 | 3 / 3 of 3 | | | |
| Held-out knee dead | P1 | 1 / 0 of 3 | 0.10 / -0.06 m/s | 32% / 65% | 0.31 / 0.22 m/s |
| | P2 | 2 / 1 of 3 | 0.39 / 0.20 m/s | 64% / 45% | 0.19 / 0.09 m/s |
| None | P1, P2 | 0 / 0 of 3 | 0.64 to 0.68 m/s | | |

- **Where a fault-trained policy survives with a changed gait, the residual cuts the planner's model error,** by half for P2 on the held-out knee (0.19 to 0.09 m/s). This is the case the earlier steps lacked.
- **It does not yet turn into better racing.** On the held-out knee the robot crawls (0.1 to 0.4 m/s) and leaves the track 30 to 65% of the time with either model. With three runs per cell, none of the differences in falls or progress is reliable.
- **Next:** train P1 and P2 the full 10,000 iterations, so they reach 2 m/s and cope better; then run the comparison with X1's batched evaluation over many trials instead of three races.

## 4. Damage injection

Background: MuJoCo Warp calls each parallel environment a "world". Some model fields can differ per world, including geom size and position, site position and PD gains. The collision settings `contype`, `conaffinity` and `condim` cannot.

Every entry in this section was checked against mjlab's code at commit `936f7a1`. None has been tried in a run yet.

### 4.1 Give the lower-leg capsules friction

**Status:** `open` · 2026-11-11

Go1's lower-leg collision capsules are frictionless (`condim 1`), and only the foot sphere has friction. After a chop the robot would stand on a frictionless stump and slide. `condim` can't vary per world, so set those capsules to `condim 3` in the model for all worlds. Intact legs rarely touch the ground with their lower legs, so normal walking shouldn't change.

### 4.2 Drop the mass change from the chop

**Status:** `open` · 2026-11-11

One Go1 lower leg, foot included, weighs 0.196 kg, which is 1.5% of the robot. Changing `body_mass` makes mjlab rerun its full physics recompute (`set_const`). In an event that runs every step, that recompute happens on every step for every world, even when nothing was chopped. Geometry, site and gain changes need no recompute.

### 4.3 Shrink and shift the geoms

**Status:** `open` · 2026-11-11

Capsules shrink around their centre, so shorten them with `geom_size` and move them up with `geom_pos`. Shrink the foot sphere to almost nothing.

### 4.4 Move or mask the foot site of the damaged leg

**Status:** `open` · 2026-11-11

A site is a named reference point on a body. Go1's foot sites (`FR`, `FL`, `RR`, `RL`) sit at the old foot centre and don't move when the geoms shrink. The reward terms `foot_clearance`, `foot_swing_height`, `foot_slip` and `soft_landing` depend on those sites or on the foot contact sensor, so they would track a foot that no longer exists.

Either move the damaged leg's site to the stump tip (`dr.site_pos`, per world) or mask those terms for that leg.

### 4.5 Relax the pose reward for the damaged leg

**Status:** `open` · 2026-11-11

The pose reward pulls every joint toward the normal stance, which fights a three-legged gait that holds the stump up.

### 4.6 Implement the chop as a class-based "step" event, not an "interval" event

**Status:** `done for motor faults` · 2026-11-24 (`mdp.motor_fault`)

mjlab events run at startup, on reset, at intervals, or on every step. Interval events re-arm after firing, so a 20 s episode could be chopped twice. A class-based term running every step can pick one chop time per episode in its `reset` hook and keep a "chopped" flag per environment.

### 4.7 Dead knee motor

**Status:** `open` · 2026-11-11

In Go1's model the knee joint is named `*_calf_joint`. A dead motor is `dr.pd_gains` with `operation="abs"` and gains (0, 0) on that joint. It needs no recompute.

## 5. Policy

### 5.1 History is one setting on the actor's observations

**Status:** `open` · 2026-11-11

The stock Go1 policy sees no history. Milestone 3 is mostly setting `history_length` on the actor observation group. Checked against the code.

### 5.2 A recurrent policy is a cheap ablation

**Status:** `open` · 2026-11-11

rsl-rl's recurrent policy (GRU or LSTM) is already available through mjlab's config, so comparing stacked history with a recurrent policy costs one extra training run.

### 5.3 Let the critic see the true damage

**Status:** `open` · 2026-11-11

Give the critic which leg is damaged, how much, and whether the motor is dead. The task already has a separate critic observation group, and privileged critic inputs usually speed up PPO.

### 5.4 Simulator rollouts will need the policy's history copied too

**Status:** `adopted`, done for the box jump on 2026-12-02 · 2026-11-11

Done in `SimMppi.load` (`mppi/sim_mppi.py`): every observation history buffer is copied from the robot into its copies, and when a copy's observations are recomputed after its state was written (on loading, and after the residual's velocity correction) the newest frame is replaced, not followed by a second one.

The box-push demo copies simulation state into planning worlds (entry 3.5). That is complete for the current policy, which sees no history. Once the policy has observation history or is recurrent, the history buffers or hidden state must be copied as well, or the planning worlds start with the wrong memory.

### 5.5 Train the policy on wider command ranges

**Status:** `open` · 2026-11-11

The baseline run stopped at the curriculum stage with forward commands up to 2.0 m/s and yaw up to 0.7 rad/s. The next stage, up to 3.0 m/s, starts exactly where the run ended, so it was never trained. The policy already extrapolates to about 2.8 m/s and 1.9 rad/s, but it falls beyond that. Training longer, or with wider ranges for forward speed and yaw, is the remaining way to make the race faster. One training run takes a little over an hour.

### 5.6 What turns the PPO policy into meta-RL

**Status:** `open` · 2026-11-12

History alone is not enough. A policy with history trained only on the undamaged robot has nothing to adapt to and learns to ignore the history. Black-box meta-RL needs three things together:

- **Memory:** the actor sees its recent observations and actions, as a stacked window or through a recurrent network.
- **A distribution of tasks in training:** many damages, starting at random times mid-episode, with some episodes undamaged. The switch has to happen during an episode, or the policy never learns to notice it.
- **A hidden task:** the actor is never told the damage. It has to infer it from how the robot responds to its own actions. The critic may be told (entry 5.3).

Training is still ordinary PPO. The adaptation happens inside the forward pass, with no weight updates at test time. This is the same idea as in-context learning in language models: the history is the context, and the damage is the task inferred from it. With a transformer over a long history it is in-context learning in the literal sense, which is how LocoFormer is usually described.

Options for the memory, from least to most work:

| Option | What it is | Work in mjlab |
|---|---|---|
| Stacked history | The actor's MLP sees the last N observations | One setting, `history_length` |
| Recurrent policy | GRU or LSTM actor, the classic form of black-box meta-RL | A config change, already supported by rsl-rl |
| Teacher and student (RMA) | A teacher sees the true damage as a latent; a student learns to predict that latent from history | Two training phases and an extra network |
| Transformer over a long context | In-context learning in the literal sense | A new policy class and much more compute |

Suggested starting point, not yet tested: stacked history of 0.5 to 1 s, which is one to two gait cycles, with the true damage given to the critic. Use the recurrent policy as an ablation.

Black-box meta-RL is one family of meta-RL, not the whole field. All families train across a distribution of tasks and differ in where the adaptation to a new task happens:

| Family | Where adaptation happens | Example |
|---|---|---|
| Black-box, memory-based | In the policy's memory, with no weight updates | RL², LocoFormer |
| Gradient-based | In the weights, by a few gradient steps at test time | MAML |
| Task inference | In an explicit latent task variable inferred from recent data | PEARL, VariBAD; RMA is a supervised relative |
| Model-based | In a dynamics model that is updated online, then used for planning | Nagabandi et al. |

Black-box fits the policy because the robot has to adapt within seconds, mid-run, with no time for trial episodes or gradient steps. Our planner is a small hand-designed case of the model-based family: its least-squares re-fit is the adaptation, and MPPI is the planning.

Why history helps, in POMDP terms (raised 2026-11-12). The damage can be treated as a hidden part of the state: which leg, how much is cut, whether the motor is dead, and whether the chop has happened yet. With that variable included, the problem is an ordinary Markov problem again, but the policy cannot observe it. That makes it a POMDP, and in a POMDP the best action depends on the belief about the hidden state, which is computed from the history of observations and actions. A policy that sees only the current observation cannot hold a belief, so it can only be robust on average.

- **Why one observation is not enough:** the same joint angles and velocities occur with and without damage. The damage shows in how the robot responds to an action over the following steps.
- **What the memory does:** it plays the role of the belief. A stacked window is a truncated version of it, which is enough if one or two gait cycles identify the damage.
- **The baseline is already a POMDP.** Friction, the centre-of-mass offset and the encoder bias are randomized and hidden from the actor, and it does not see contacts or its height. Without history it is robust to them, not adapted to them.
- **The privileged critic** is the critic being given the hidden state, which is allowed because the critic is only used in training.
- **The planner does the same inference explicitly.** Its residual fit is a point estimate of how the hidden damage changes the planar motion. Pulling the fit toward zero acts as a prior, and forgetting old samples allows the hidden state to change.

Names for this setting that are worth citing, to be checked against the papers: hidden-parameter MDP (Doshi-Velez and Konidaris), hidden-mode MDP for a hidden state that switches (Choi, Yeung and Zhang), and Bayes-adaptive MDP for the meta-RL view (Duff).

Ways to check that the policy really adapts and is not just robust:

- **Against the no-history policy** trained on the same damages (rows 1 and 2 of the experiments table). The gap is the value of adaptation.
- **Recovery curve:** tracking error against time since the chop should fall over a second or two, not jump to a new steady level.
- **History ablation at test time:** blank or shuffle the history. Performance after damage should drop.
- **Probe:** the damage should be decodable from the policy's hidden features.

### 5.7 A residual dynamics model for the walking policy too

**Status:** `open` · 2026-11-20

Raised by cpw: use the residual idea at both levels, in the planner and in the walking policy. The policy would get an online estimate of how the robot's dynamics have changed, as an extra input.

- **The planner's residual cannot be reused as it is.** It describes the base's motion over the ground with a few numbers. It does not say which leg or joint is faulty, and that is what the policy needs in order to change its gait.
- **A joint-level residual would.** The recipe is the same and the signal is different: a nominal model of how each joint follows its target, fitted on the healthy robot, and an online fit of that model's recent errors. A dead motor shows up as a joint that does not follow its target. The result is one or two numbers per joint.
- **It has to be part of training.** The policy must be trained with the residual as an input, so the estimate has to be computed inside the training environment for thousands of robots at once. That is cheap to compute, but it makes the Policy role's training depend on this work.
- **How it relates to history.** The residual is a hand-designed summary of the recent past. A history policy has to learn its own summary. So the two can be compared directly: designed adaptation against learned adaptation.
- **Effect on the comparison in 2.1.** The two factors would become "history, yes or no" and "residual model, yes or no", with the residual feeding both layers. Telling the planner's residual apart from the policy's would need two more controllers. Not decided.

Order agreed with cpw on 2026-11-20: build the planner's residual first, because it needs no training and is already designed. Build the joint-level one second, and treat it as an exploration until the first one works. Agree the joint-level residual's interface with the Policy role early. None of this is tested.

**First version, 2026-11-24** (`src/mjlab/tasks/velocity/mdp/joint_residual.py`, fitted by `mppi/fit_joint_model.py`):

- **Nominal model: a small network, not a linear model per joint.** A linear model of each joint's velocity change from its tracking error and velocity explains only 20 to 50% of it (contacts and the other joints matter). A network over all joints' positions, velocities and tracking errors explains 93 to 98%, on held-out healthy robots.
- **Signal: a one-sided shortfall, not a fitted gain.** A Kalman filter on a gain and an offset per joint, like the planar residual, flagged healthy joints about 20% of the time: the effective gain swings with the gait. A weak motor differs only when it hits its torque limit, and then the joint moves toward its target less than predicted. The score is that shortfall, in units of the model's usual error, averaged over 0.5 s. Impacts push the error both ways and average out.
- **Threshold:** set so that 5% of healthy robots cross it within 20 s, under random commands up to 3 m/s.
- **Detection, baseline policy, 512 faulty robots:** torque below 10% of normal, 100% detected, median 0.54 s, right joint 89%; 10 to 25%, 56% detected, median 0.86 s; 25 to 50%, 31% detected, median 5.2 s. A motor that keeps a quarter of its torque rarely changes how the joint moves, and rarely matters.
- **As a policy input:** the observation term `joint_fault_score` computes it inside the training environment for every robot, divided by the threshold. The task `Mjlab-Velocity-Flat-Unitree-Go1-Fault-Score` trains a policy that sees it.
- **Known limit:** the nominal model is fitted to the baseline policy's gait. A policy that walks differently would need its own fit.

## 6. Demo and setup

### 6.1 Record the chop video in mjlab itself

**Status:** `open` · 2026-11-11

The plan records the chop in CPU MuJoCo. That may not be needed: mjlab's video renderer copies each world's geom size, position and color. The lower-leg mesh can be hidden and a shortened stump capsule shown in the same run. Checked against the code, not yet tried.

### 6.2 Pin commit `936f7a1`, not the v1.6.0 tag

**Status:** `open` · 2026-11-11

The fork is v1.6.0 plus 60 commits, including the upgrade from MuJoCo 3.11 to 3.16. The baseline ran on that commit, so pinning it keeps later runs comparable.

### 6.3 Box-jump demo: the main demo from 2026-11-24

**Status:** `scene built` · 2026-11-24

cpw changed the story: the main demo is now a run along a long box to build up speed and a jump onto a smaller box, while gravity and foot friction change; the robot has to adapt in time to land on the box. Motor faults become a bonus task.

**Numbers, picked as a starting point** (in `src/mjlab/tasks/box_jump/course.py`, `DEMO_*`; to retune once a jump policy exists):

| What | Value | Why |
|---|---|---|
| Long box | 6.0 x 1.0 m, top 0.4 m above the ground | 5.5 m of run-up from the spawn point reaches 2 to 3 m/s with room to spare |
| Gap | 0.5 m | Near Go1's body length (0.65 m); published robots of its size leap 0.6 m (Zhuang et al., Robot Parkour Learning, 2023) |
| Landing box | 1.0 x 1.0 m, same height | Short enough that a 20 to 40% error in jump length misses it |
| Gravity after the change | 7 to 12 m/s^2 (nominal 9.81) | Same take-off lands 40% farther at 7, 18% shorter at 12 (point mass) |
| Foot friction after the change | 0.4 to 1.0 (nominal 1.0; training saw 0.3 to 1.5) | At 0.4 the robot slides about 0.7 m when braking from 2 m/s, against 0.2 m at 1.0 (point mass) |
| When | 2.5 m before the edge | About 1 s before take-off at 2.5 m/s |

**Friction is the feet's.** Go1's foot geoms have contact priority, so their friction is the friction of every foot contact and the boxes' own friction does not matter. Changing "the ground's" friction means changing the feet's, as the existing training randomization does.

**Built:**

- `BoxJumpCourseCfg`, a terrain tile with the course. Its gap and landing-box length can grow with difficulty for a curriculum; `layout(difficulty)` gives where the parts are relative to the spawn point.
- Per-robot gravity: mjlab can now expand nested model fields such as `opt.gravity`. MuJoCo Warp already reads gravity per world.
- `physics_change`, a step event: each episode, gravity and foot friction start at nominal or at a random value, and change once when the robot passes a line a set distance from its spawn point.
- `mppi/demo_box_jump.py`: the velocity policy runs a fixed speed ramp at the gap. It reaches 2.57 m/s, the change comes at 2.3 s, and at the edge its front legs hit the face of the landing box and it drops into the gap. As expected: it has no jump skill.

**Not built yet:** a jump skill (the critical path), a jump model for the planner (run-up plus ballistic flight), and a task with rewards for landing on the box.

**MPPI today plans only (vx, vy, wz):** forward, sideways and turning speed, 10 steps of 0.1 s. Nothing vertical, no take-off timing.

### 6.4 Compute cost of a full-model sampling planner (DIAL-MPC style)

**Status:** `measured` · 2026-11-24

DIAL-MPC (LeCAR lab, arXiv 2409.15610) jumps with no learned policy: MPPI-style sampling over joint torques, rolling out the full robot model, with the jump given only by contact and body-position targets. It reports 50 Hz replanning on an RTX 4090 with 2,048 samples over 0.4 s (20 steps), and the 0.6 m crate climb took about 30 s to plan 2 s (not real time). It does not adapt online, and shows no running jumps.

**Our cost** on the RTX 5080, Go1 on the box course in mjlab (MuJoCo Warp). One planning iteration means copying the current state into every world and rolling out noisy joint targets, so the robots move, as in a real plan. Times in ms:

| Samples | Timestep | 0.4 s horizon | 1.0 s horizon |
|---|---|---|---|
| 256 | 5 ms | 61 | 157 |
| 1,024 | 5 ms | 82 | 211 |
| 2,048 | 5 ms | 109 | 286 |
| 4,096 | 5 ms | 169 | 445 |
| 8,192 | 5 ms | 288 | 755 |
| 2,048 | 10 ms | 67 | 173 |
| 1,024 | 20 ms | 29 | 73 |
| 2,048 | 20 ms | 41 | 106 |

- **Samples are cheap, steps are not.** Each physics step has a floor of roughly 0.8 to 1.5 ms however few worlds there are, so the horizon and timestep set the cost.
- **Moving robots cost two to three times more than standing ones** (110 against 47 ms for 2,048 samples over 0.4 s). The solver needs more iterations, and MuJoCo Warp floods "linesearch iterations limit reached" warnings (`ls_iterations` 20).
- **Real time at 50 Hz (20 ms) is out of reach**, even for one iteration at the cheapest setting.
- **A simulated demo can still run it** if the simulated robot waits for the planner. For example, 2,048 samples, 1 s horizon, 10 ms timestep, 2 iterations, replanning at 50 Hz is about 17 s of compute per simulated second.
- **Not measured:** cheaper contact settings for planning worlds (condim 3, fewer solver iterations). The 20 ms timestep stayed stable under random joint targets but was not tested on running or landing impacts.

### 6.5 The jump policy: take-off command split, with accelerometer

**Status:** `training` · 2026-11-24

cpw chose this split: the policy runs, takes off on command with a commanded vertical speed, lands and brakes; the planner decides the run-up speed and when to trigger, predicting the landing point from a ballistic model with gravity and friction estimated online.

**Tasks:** `Mjlab-BoxJump-Unitree-Go1` (no history) and `Mjlab-BoxJump-Unitree-Go1-History` (0.5 s of history, the main policy), in `src/mjlab/tasks/box_jump/`.

- **Output:** 12 joint position targets at 50 Hz, as for the velocity policy.
- **Actor inputs:**
  - the velocity policy's body inputs;
  - the IMU accelerometer, which reads gravity plus the trunk's acceleration;
  - the command `(vx, vy, wz, vz)`: `vz` is 0 while running; above 0 it means take off now at that vertical speed, held until touch-down. (A separate jump flag was dropped on 2026-11-24 at cpw's request: same information, no mode bit.);
  - the course ahead: distance to the edge and to the start and end of the landing box.
  - The history variant sees 25 past steps of everything except the command and the course: 1,207 inputs.
- **Critic adds:** true gravity and foot friction, trunk height, jump phase, and foot contacts.
- **The coach (the planner's stand-in in training):** steers along the centre line, ramps the run-up speed, triggers the jump so the trunk lifts off about 5 cm before the edge, and sets the vertical speed from a ballistic flight under the episode's true gravity, aiming the trunk 5 to 30 cm past the start of the landing box (±10% noise). After touch-down it commands a stop. The run-up speed is raised where needed so the take-off speed stays at most 2 m/s.
- **Phases:** run, take-off (triggered, feet still down), flight (all feet off for two steps), landed (first touch-down).
- **Rewards:**
  - planar velocity tracking, plus no vertical motion on the ground;
  - yaw rate;
  - at lift-off, once: closeness to the commanded vertical and forward speed (weight 300, worth up to 6);
  - upward push while taking off;
  - on the landing box after touch-down;
  - flat body, action rate, joint limits, torques, thigh and shank contacts;
  - falling: -200, worth -4.
- **Ends on:** trunk below the box tops, tilt over 80 degrees, trunk contact, or 6 s.
- **Curriculum:** 10 rows, gap 0.1 to 0.7 m, landing box 2.0 to 1.0 m. Landing on the box moves an environment up a row; anything else moves it down.
- **Gravity and friction:** each episode starts with gravity 7 to 12 m/s^2 and foot friction 0.4 to 1.2. In half of the episodes both change once on the run-up, to 7 to 12 and 0.4 to 1.0.

### 6.6 The planner side of the jump

**Status:** `built, waiting for the trained policies` · 2026-11-24

- **`mppi/jump_planner.py`, the planner:**
  - For every robot at once, it searches a grid of run-up speed (1 to 3 m/s) and take-off vertical speed (0.5 to 2 m/s) through a jump model, and replans every step until the trigger.
  - The model has four parts:
    - **Take-off:** the trunk lifts off just before the edge, at the speed the robot can still reach.
    - **Flight:** ballistic under the estimated gravity.
    - **Calibration:** the policy's actual take-off speed for a commanded one.
    - **Landing check:** the trunk must touch down past the start of the box and brake to a stop before its end, at a deceleration set by friction × gravity.
  - It keeps the plan with the largest margin to both ends.
- **Gravity estimate: momentum balance.** Gravity = average upward foot force ÷ mass − trunk vertical acceleration, using the contact sensor's force at every physics step.
  - Reading the accelerometer once per 20 ms policy step read 2 to 3 m/s^2 low while running, because it missed the short foot impacts. A real IMU integrates at a high rate, so this was a simulation artefact.
  - At the trigger the new estimate is within 0.12 m/s^2 (median).
- **Friction estimate.** Slipping feet show the friction; gripping feet bound it from below. It starts at a prior of 1.0. On the first, flawed checkpoint it read about 0.3 low at the trigger: conservative.
- **`mppi/run_box_jump.py`:** runs the policy with the planner on the demo course across many robots, with gravity and friction from one of three sources:
  - `nominal`: fixed at 9.81 and 1.0;
  - `online`: the estimates above;
  - `oracle`: the simulator's true values.
  - Every source sees the same changes. `--video` records robot 0.
- **`mppi/fit_jump_model.py`:** calibrates the jump model to a policy:
  - take-off vertical speed against the command and gravity;
  - forward speed;
  - trigger-to-lift-off time;
  - touch-down beyond the point-mass flight;
  - braking efficiency.
  - It saves `jump_model.json` next to the checkpoint.
- **The jump command** has a `coach=False` mode, in which a planner sets the plan through `set_plan`.

**First run, on a flawed early checkpoint** (iteration 250 of the first training, 64 robots, gravity 7 to 12 and friction 0.4 to 1.0 after the change):

| Source | Lands on box | Falls |
|---|---|---|
| Nominal | 61% | 39% |
| Online | 70% | 16% |
| Oracle | 92% | 6% |

A second run with 128 robots gave 66%, 76% and 74%, so these early numbers are noisy. The calibration on that checkpoint showed why: the policy ignored the take-off command (R^2 0.02).

**The flaw, fixed:** the first training counted the running gait's brief moment with all feet in the air as a lift-off, so the policy was never pushed to follow the commanded take-off speed (median error 1.3 m/s). A lift-off now needs three steps in the air with the trunk rising at 0.25 m/s or more, and the take-off reward is wider. In the retrained no-history policy the error is 0.30 m/s by iteration 200.

**After removing the jump flag** (no-history policy at iteration 300 of 3,000, calibrated planner, 2026-11-24):

- **Calibration:** the policy follows the take-off command better than the flawed one did, but not fully: actual vertical speed = 0.62 + 0.65 × commanded (R^2 0.30). From where it actually takes off, touch-down is within about 6 cm of the flight model plus a fixed -16 cm offset. The fitted braking, 1.11 × friction × gravity, is optimistic: landing impacts press the feet harder than the robot's weight.

| Case (256 or 64 robots) | Fixed values | Online estimates | True values |
|---|---|---|---|
| Full range: gravity 7 to 12, friction 0.4 to 1.0 (256) | 49% | 84% | 74% |
| Gravity 7.5, friction 0.8 (64) | 0% | 72% | 45% |
| Gravity 7, friction 0.5 (64) | 0% | 2% | 2% |

Share that land and stay on the box.

- **Fixed values fail as expected:** the planner believes gravity is 9.81, so the robot overshoots the box.
- **Online beats the true values,** because the friction estimate reads low and makes the planner gentler. Given the true friction, the optimistic braking model plans landings the robot cannot stop from. The braking model needs a conservative fit.
- **Gravity 7 with friction 0.5 is beyond this early policy:** it lands on target, then bounces and slides off.
- **Video bug, fixed:** the renderer drew two neighbouring robots on top of robot 0, because every robot shares one course. Videos recorded before the fix (`box_jump_800_*`) show other robots' falls; their statistics are unaffected. The runner now sets `max_extra_envs=0`. Comparison videos are stacked in rows (cpw's preference).

### 6.7 MPPI for the jump

**Status:** `built and working` · 2026-11-24

cpw asked for the jump to be planned by MPPI rather than the grid search.

- **What `mppi/jump_mppi.py` plans:** for every robot at once, a run-up speed profile over 4.5 s (6 knots), a trigger time and a take-off speed. The update is the same as in `mppi/core.py`, batched over robots: noise around the current plan, costs normalized by their spread, softmax weights, 3 iterations, and a warm start shifted by the time elapsed. It replans every 0.1 s and takes about 60 ms for 256 robots on the shared GPU.
- **Rollout model** (calibrated):
  - **Run-up:** the speed settles at an offset and gain of the command (0.83 + 0.65 × command), no faster than the top acceleration (2.2 m/s^2) or traction (friction × gravity).
  - **Take-off:** push-off for 0.12 s, then lift-off at the calibrated vertical speed (-0.12 + 1.12 × command, R^2 0.80).
  - **Flight:** ballistic under the estimated gravity, with touch-down 0.19 m short of the point-mass prediction.
  - **Braking:** 0.89 × friction × gravity, the 20th percentile, so the planner does not count on the robot's best stops.
- **Cost:** touch-down outside the landing window or lift-off past the edge (20 per metre), a reward for margin up to 0.25 m, a small cost on take-off speed, and smoothness of the speed profile.
- **Videos:** they always draw the sampled plans coloured by cost, the chosen plan (cyan) and the path driven (white). The chosen plan stays frozen after the trigger, to compare prediction with reality.
- **Calibration fixes:**
  - the run-up speed has no real lag; the earlier first-order lag fit was meaningless;
  - the speed trace now records the command the policy acted on;
  - braking uses a low percentile.

**Results** (no-history policy at iteration 900, 256 robots over gravity 7 to 12 and friction 0.4 to 1.0, changed 2.5 m before the edge):

| Planner | Fixed values | Online estimates | True values |
|---|---|---|---|
| MPPI | 82% (0.11 m) | 100% (0.09 m) | 100% (0.07 m) |
| Grid | 56% (0.18 m) | 97% (0.19 m) | 95% (0.20 m) |

Share that land and stay on the box (median touch-down error).

Hard case, gravity 7 and friction 0.5, 64 robots, MPPI: 0% with fixed values, 100% with online estimates, 100% with the true values. With the online or true values, MPPI runs fast early, slows to about 1 m/s before the edge, jumps high (2 m/s up), lands and stops. The grid search could not plan a slow-down and managed 2% in this case. Video: `logs/mppi/box_jump_mppi_hard_rows.mp4`.

**Final policies** (3,000 iterations each, calibrated, MPPI, 512 robots over gravity 7 to 12 and friction 0.4 to 1.0 changed 2.5 m before the edge; 2026-11-24):

| Policy | Fixed values | Online estimates | True values |
|---|---|---|---|
| No history | 73% (23% fall) | 99.0% | 99.2% |
| History (0.5 s) | 87% (1% fall) | 99.2% | 99.2% |

Share that land and stay on the box.

- **With the planner adapting,** both policies land on the box nearly every time.
- **Without it,** the policy with history copes much better (87% against 73%, and 1% falls against 23%). This is the four-way comparison: planner adaptation dominates, and policy history helps where the planner does not adapt.
- **Hard case, gravity 7 and friction 0.5 (64 robots):**
  - no history: 2%, 97% and 94% (fixed, online, true values);
  - history: 8%, 92% and 97%.
- **Calibration of the final policies:**
  - no history: take-off vertical speed -0.13 + 1.07 × command (R^2 0.85), braking 1.09 × friction × gravity at the 20th percentile;
  - history: 0.21 + 0.88 × command (R^2 0.70), braking 1.13.
- **Videos:** `logs/mppi/box_jump_final_hard_rows.mp4` and `box_jump_final_history_hard_rows.mp4`. They now use a chase camera (behind and to the left of the robot), so the planned jump at the end of the course is in view from the first frame. A speed-along-the-course chart shows the sampled speed profiles, the chosen one and the speed actually run. Before the change, the side camera followed the robot too closely to show the plan's jump until about 2 m from the edge, and the sampled plans' run-ups all overlapped on one line.

### 6.8 Reference + short-horizon MPPI, and how fast it adapts

**Status:** `built and measured` · 2026-11-24

cpw found the long-horizon visualization odd: the plan showed the jump from the first step. DIAL-MPC and MuJoCo MPC, checked in their source, both plan over 0.25 to 0.5 s with running costs only. A time-indexed target or reference, set from above, carries the long-term structure:
- DIAL-MPC moves the body and foot targets 0.4 m every 1 s;
- MuJoCo MPC's backflip follows a hand-computed height and orientation reference, with g fixed at 9.81.

cpw chose the same structure, since the project's focus is fast adaptation.

- **`ReferencePlanner` (`mppi/jump_planner.py`):** a global grid over take-off speed and take-off vertical speed, recomputed every 0.1 s from the latest gravity and friction estimates. It counts only take-off speeds the robot can still reach by speeding up or slowing down. It outputs the take-off point and speed, the vertical speed, the landing target, and an approach-speed curve.
- **`JumpTrackingMppi` (`mppi/jump_mppi.py`):** MPPI over 1 s that tracks the reference. It may put the jump beyond its horizon.
  - Its cost tracks the reference speed and the reference position over time. It also penalizes waiting when the reference jumps within the horizon, puts the trigger at the reference's time and the lift-off at its point, and keeps the take-off speed near the reference while landing inside the window.
  - A first version without the time-indexed terms never jumped: waiting cost nothing as long as the robot never reached the take-off point, so it slowed down and stopped. That is why the other projects index their targets by time.
- **Videos:** a short predicted path at first, the reference's take-off line and landing spot in purple, and the jump arcs only once the jump enters the horizon. `logs/mppi/box_jump_tracking_hard_rows.mp4`.

**Adaptation test** (`mppi/eval_adaptation.py`, `logs/mppi/eval_adaptation.txt`): no-history final policy, 256 robots, gravity 7 to 12 and friction 0.4 to 1.0, changed at a line closer and closer to the edge.

| Change before edge | Planner | Fixed | Online | True | Gravity error at trigger | Change to trigger |
|---|---|---|---|---|---|---|
| 2.5 m | long MPPI | 73% | 100% | 100% | 0.20 m/s^2 | 0.66 s |
| 2.5 m | tracking | 63% | 100% | 100% | 0.19 | 0.62 s |
| 1.5 m | long MPPI | 74% | 96% | 100% | 0.63 | 0.26 s |
| 1.5 m | tracking | 65% | 98% | 100% | 0.54 | 0.30 s |
| 1.0 m | long MPPI | 71% | 86% | 98% | 1.01 | 0.10 s |
| 1.0 m | tracking | 65% | 85% | 98% | 0.86 | 0.14 s |
| 0.5 m | long MPPI | 77% | 79% | 77% | 1.34 | -0.06 s |
| 0.5 m | tracking | 70% | 77% | 69% | 1.27 | -0.04 s |

- **The two planners adapt equally fast.** Both replan every 0.1 s.
- **The estimator is the bottleneck.** With the true values both stay at 98 to 100% down to 1.0 m before the edge, 0.1 s before the trigger. With the online estimates success falls to 85%, because the gravity estimate (0.3 s time constant) is still about 1 m/s^2 off at the trigger.
- **At 0.5 m the change comes after the trigger,** so no planner can help: about 75% whatever the source.
- **Next:** a faster gravity estimate, for example detecting the step change and resetting the filter.

### 6.9 DIAL-MPC on the box-jump course

**Status:** `built, first results` · 2026-11-24

cpw asked to see DIAL-MPC itself, kept out of `mppi/`: `dial/core.py` and `dial/box_jump.py`.

- **Planner (`dial/core.py`):** the authors' algorithm from their `dial_core.py`.
  - Sampling: 2,048 samples over a 0.4 s horizon (20 control steps of 0.02 s) with 6 nodes; noise grows 0.9x per node towards the end of the horizon and shrinks 0.5x per round.
  - Rounds: 10 on the first step, then 2 per step.
  - Update: softmax weights at temperature 0.05 on rewards relative to the current plan, divided by their spread; the first node is fixed and the plan shifts one step after each control step.
  - Our only change: nodes joined linearly, not by a quadratic spline.
- **Task (`dial/box_jump.py`):** joint targets planned directly (±0.8 rad around standing), with no learned policy.
  - The rollouts run in a second, batched copy of the course with the planner's belief about gravity and foot friction (fixed, online estimates, or true).
  - Rewards in DIAL's style, as means over the horizon: a body target moving along the course at 1.5 m/s and stopping over the landing box, height, upright, yaw, forward speed, a trot foot-height schedule before the gap, feet on the landing box, and penalties for feet or trunk below the box tops.
- **Planning physics step matters.** With DIAL's 0.02 s step against our robot simulated at 0.005 s, the robot lost its footing within 2 s, before the gap, whatever the target speed. With 0.01 s (two physics steps per control step) it runs the course. The authors plan and simulate with the same 0.02 s model.
- **First result,** gravity 7 and friction 0.5 from 2.5 m before the edge, one robot per source:
  - fixed values: jumps short and tumbles off the front edge of the box;
  - online estimates and true values: both land on the box and stop.
  - Planning takes 118 ms per 20 ms control step (2,049 worlds), about 6x slower than real time.
  - Video: `logs/dial/box_jump_rows.mp4`. More seeds in `logs/dial/seeds.txt`.

**With 5 seeds** (seeds 0 to 4, same hard case): fixed 0/5, online 1/5, true values 3/5 land and stay on the box. Most misses end 5.8 to 5.95 m along: short of the box or on its front edge (the gap is 5.5 to 6.0 m), and 3 of the online misses fell. Seed 0, the video, was a lucky run for the online case. In the same case the MPPI + RL planner lands 100% of 64 robots with online estimates.

The online estimators were built around the RL policy's gait and may read DIAL's gait worse; this has not been checked.

Still to try for DIAL: a 0.005 s planning step (matching the robot exactly, about 2x slower), more rounds or samples per step, and a stage-based jump reward like the authors' sequential jump.

**Horizon, 10 seeds each** (gravity 7, friction 0.5 from 2.5 m before the edge; `logs/dial/tune_*_10seeds.txt`):

| Horizon | Fixed | Online | True | Planning per 20 ms step |
|---|---|---|---|---|
| 0.4 s (DIAL's default) | 0/10 (1 fell) | 4/10 (4 fell) | 10/10 | about 120 ms |
| 0.8 s (10 nodes) | 1/10 (4 fell) | 10/10 | 10/10 | about 250 ms |

- **0.4 s is too short for this task** (cpw's suspicion). At 1.3 m/s it sees about 0.5 m ahead. At lift-off the touch-down sits at the very end of the horizon and the braking beyond it, so the plan cannot prepare for landing and stopping on a 1 m box.
- **With 0.8 s, online estimates are as good as the true values.** Fixed values still fail.
- **Cost:** about 12x slower than real time, against MPPI + RL planning 256 robots in about 60 ms per 0.1 s.
- **The authors' 0.4 s horizon** was for standing hops of 0.4 m every 1 s, with no run-up or braking.
- **Video:** `logs/dial/box_jump_h08_rows.mp4`. In its seed the fixed-values robot also landed, which is the 1-in-10 exception.

### 6.10 A faster gravity estimate: the whole robot's momentum

**Status:** `built and measured` · 2026-11-25

The first gravity estimate used the trunk's velocity in the momentum balance. The legs are about a quarter of the mass and swing fast, so their momentum changes read as gravity, and it needed a 0.3 s average.

`CentroidalGravityEstimator` (`mppi/jump_planner.py`) uses the centre-of-mass velocity of all bodies. Over one policy step, the feet's upward impulse minus the change of total momentum is then almost exactly mass × gravity × step. The estimate is the median of the last 5 steps (0.1 s). Samples outside 2 to 25 m/s^2 are ignored: a robot lying on the course carries its weight on its body, not its feet, and reads near zero. Online estimates passed to the planner are clamped to plausible values, and the MPPI replaces NaN costs.

**Measured** (128 robots, full range, online):
- trunk estimator: error while running median 0.16 and 90th percentile 0.81 m/s^2; time to within 0.3 m/s^2 after a change: median 0.80 s, 90th percentile 1.06 s;
- whole-robot estimator: 0.04 and 0.14 m/s^2; median 0.06 s, 90th percentile 0.08 s, about 13 times faster.

**Adaptation test again** (tracking planner, 256 robots; `logs/mppi/eval_adaptation_centroidal.txt`):

| Change before edge | Online, trunk estimator | Online, whole-robot estimator | True | Gravity error at trigger (trunk, whole-robot) |
|---|---|---|---|---|
| 2.5 m | 100% | 100% | 100% | 0.19, 0.04 |
| 1.5 m | 98% | 100% | 100% | 0.54, 0.04 |
| 1.0 m | 85% | 89% | 97% | 0.86, 0.05 |
| 0.5 m | 77% | 76% | 69% | about 1.3 (the change comes after the trigger) |

**What is left at 1.0 m** (a rerun gave 86%): both estimates are accurate at the trigger.
- Gravity error: median 0.05 m/s^2.
- Friction minus true: median -0.07, the same for misses and successes.
- So the gap to the true values is reaction time. The change comes only 0.14 s before the trigger; the median needs 3 steps (0.06 s) to switch, and the planner replans every 0.1 s. The plan's run-up was set with the old values.
- Next: replan every policy step near the edge, and a shorter median window.

**Faster reaction** (2026-11-25): the planner now replans every control step (0.02 s) once a robot is within 1.5 m of the edge, and the gravity median uses 3 steps (0.06 s). Adaptation test again (tracking planner, 256 robots; `logs/mppi/eval_adaptation_fast.txt`):

| Change before edge | Fixed | Online | True | Gravity error at trigger | Change to trigger |
|---|---|---|---|---|---|
| 2.5 m | 73% | 100% | 100% | 0.06 m/s^2 | 0.60 s |
| 1.5 m | 71% | 100% | 100% | 0.06 | 0.28 s |
| 1.0 m | 70% | 99% | 100% | 0.06 | 0.12 s |
| 0.5 m | 75% | 86% | 75% | 1.32 | -0.06 s |

- **At 1.0 m, online now matches the true values:** 99% against 100%. The change comes only 0.12 s before the trigger.
- **At 0.5 m the change comes after the trigger,** so the planner cannot use it. Online's 86% against 75% for the true values most likely comes from the friction estimate reading low, which gives more braking room. Not verified.

**Video:** `logs/mppi/box_jump_late_change_rows.mp4`, with gravity 7 and friction 0.5 changing 1.0 m before the edge. Over 64 robots: fixed 0%, online 100%, true 98%. With fixed values the robot jumps high (vz 1.95 m/s) and overshoots the box. With online or true values it switches to a low, fast jump (about 0.85 m/s up at about 2.9 m/s), lands and stops.

**Why the history policy fails the late change** (2026-11-25; 256 robots each, gravity 7 and friction 0.5 changing 1.0 m before the edge, tracking planner with the whole-robot estimator):

| Policy | Online | True | Misses that slid off the far end | Stop distance after touch-down (median) |
|---|---|---|---|---|
| No history | 99% | 99% | 1% | 0.28 m |
| History | 72% | 45% | 28% (online), 55% (true) | 0.62 to 0.75 m when it succeeds, 1.06 to 1.29 m when it misses |

- **Same approach, different braking.** Both policies reach the edge at about 2.9 to 3.1 m/s, because the change leaves no time to slow down, and both touch down about 6.05 to 6.2 m along. The history policy then brakes far worse on the slippery box and slides off the far end. The box leaves about 0.9 m.
- **Not the planner or the estimators.** The no-history policy's stop is far shorter than friction × gravity alone allows (about 16 m/s^2 against 3.5), presumably because it lands hard and uses the impact's normal force to brake; not verified.
- **The planner's braking model** is close for the history policy's misses (1.0 to 1.04 m predicted) but very pessimistic for the no-history policy (1.2 m predicted, 0.28 m actual).
- **Fixes:**
  - **Policy, the real fix:** train the history policy to stop faster after landing, for example a stronger penalty on forward speed after touch-down.
  - **Planner:** fit braking against landing speed for each policy, which helps only when the change comes early enough to slow down.
- **Video:** `logs/mppi/box_jump_late_change_braking_rows.mp4`, the two policies with the true values, one above the other.

### 6.11 Robust jump policies: targeted training and more randomization

**Status:** `done` · 2026-11-25 (the history variant still lands short in a few percent of hard cases, see below)

cpw asked for much more domain randomization to prevent failures like the history policy's late-change braking. That case (gravity 7, friction 0.5, change 1.0 m before the edge) was already inside the training distribution; the policy had not learned the skill. The robust variants therefore target the skill and add moderate randomization.

- **Tasks:** `Mjlab-BoxJump-Unitree-Go1-Robust` and `Mjlab-BoxJump-Unitree-Go1-History-Robust`, trained 8,000 iterations each, against 3,000 before.
- **Stopping:** a new penalty on squared forward speed after touch-down (`speed_after_landing`, weight -2).
- **Harder changes:**
  - the change now comes 0.5 to 3.5 m before the edge, in 60% of episodes;
  - a third of changes draw low gravity (7 to 8.5) with low friction (0.35 to 0.6);
  - friction goes down to 0.35.
  - In a check, 53% of new gravity draws were below 8.5 and 57% of new friction draws below 0.6.
- **More randomization, named `dr_*`:**
  - trunk mass ×0.8 to ×1.35, about -8% to +15% of the whole robot, like a payload;
  - PD gains ±10%;
  - motor torque limits ×0.8 to ×1.1;
  - small pushes every 1.5 to 3 s (±0.3 m/s, ±0.3 rad/s).
  - Evaluations drop the `dr_*` events and run the nominal robot, so results stay comparable and the estimators' nominal mass holds.
- **After training** (`scratchpad robust_pipeline.sh`, log in `logs/mppi/robust_pipeline.txt`): calibrate both, run the adaptation test, and run the late-change hard case with braking statistics and videos.

**Braking model, refitted** (2026-11-25, while the robust policies train): the planner's braking was friction × gravity × an efficiency. That was far off for the no-history policy: 1.2 m predicted against 0.28 m actual in the late-change case.

- **New model** (`stop_distance` in `mppi/jump_planner.py`): stop = offset + max(v - v_impact, 0)^2 / (2 × efficiency × friction × gravity). The landing impact takes away up to `brake_impact_speed`, and friction brakes the rest.
- **Fit:** `fit_jump_model.py` fits it by quantile regression to the 80th percentile of stopping distance, so the planner does not count on its best stops. Efficiency is kept at least 0.3 so it extrapolates sensibly to faster landings.
- **On the old no-history policy's data:** median stop 0.22 m; the new model predicts 0.27 to 0.30 m and covers 80% of stops, against 0.58 m for the old model.
- **Defaults** (no impact, no offset) reproduce the old model, so older `jump_model.json` files still work. A unit test checks that defaults give the old formula and that the fit recovers a known impact speed.

**Results** (2026-11-25, 8,000 iterations each, calibrated with the new braking model; checkpoints `logs/rsl_rl/go1_box_jump_robust/2026-11-25_01-56-40/` and `logs/rsl_rl/go1_box_jump_history_robust/2026-11-25_01-56-10/`, `model_7999.pt`):

- **Calibration:**

  | | No history, robust | History, robust |
  |---|---|---|
  | Take-off vz fit, R^2 | 0.95 | 0.76 |
  | Trigger to lift-off | 0.115 s | 0.121 s |
  | Touch-down past the point-mass flight (spread) | -0.143 m (0.081 m) | -0.190 m (0.098 m) |
  | Braking fit | impact takes 1.45 m/s over 0.18 m, then 0.91 of friction × gravity | impact 0.02 m/s over 0.09 m, then 2.42 of friction × gravity |
  | Median stop | 0.15 m (1,023 of 1,024 stopped) | 0.19 m (926 of 1,024 stopped) |

- **Adaptation test** (`eval_adaptation`, 256 robots, gravity 7 to 12, friction 0.4 to 1.0; success with fixed / online / true values):

  | Change before the edge | No history, old (6.10) | No history, robust | History, robust |
  |---|---|---|---|
  | 2.5 m | 73 / 100 / 100% | 95 / 100 / 100% | 83 / 100 / 99% |
  | 1.5 m | 71 / 100 / 100% | 90 / 100 / 100% | 78 / 100 / 100% |
  | 1.0 m | 70 / 99 / 100% | 86 / 100 / 100% | 80 / 99 / 97% |
  | 0.5 m | 75 / 86 / 75% | 96 / 94 / 96% | 86 / 82 / 86% |

- **Late-change hard case** (gravity 7, friction 0.5, change 1.0 m before the edge, 256 robots). "Slid off" landed on the box and slid off its far end; "short" touched down with the trunk less than 0.5 m past the edge and did not end on the box. Stops are from touch-down to the final position.

  | Policy | Values | Success | Slid off | Short | Stop, median / 90th pct |
  |---|---|---|---|---|---|
  | No history, old | online | 99.2% | 0.8% | 0% | 0.28 / 0.47 m |
  | No history, old | true | 99.2% | 0.8% | 0% | 0.29 / 0.45 m |
  | No history, robust | online | **100%** | 0% | 0% | 0.24 / 0.32 m |
  | No history, robust | true | **100%** | 0% | 0% | 0.23 / 0.32 m |
  | History, old | online | 71.9% | 27.0% | 1.2% | 0.69 / 1.15 m |
  | History, old | true | 45.3% | 38.7% | 16.0% | 1.09 / 1.51 m |
  | History, robust | online | 96.1% | 0% | 3.9% | 0.41 / 0.88 m |
  | History, robust | true | 93.0% | 0% | 7.0% | 0.60 / 1.03 m |

  The "short" column is an artifact of the touch-down bug described below: with touch-down detection fixed, every failure of the robust history policy slid off the far end. With fixed values (64 robots, video runs): 25% for the robust no-history policy and 19% for the robust history policy, against 0% for the old policies. Videos: `logs/mppi/box_jump_late_change_robust_rows.mp4` and `logs/mppi/box_jump_late_change_history_robust_rows.mp4`.

- **What it means:**
  - **The no-history robust policy is the one to use.** It lands more precisely (5th to 95th percentile of touch-down 0.48 to 0.64 m past the edge, against 0.40 to 0.69 m before) and stops in under a third of a metre in 90% of the hard cases.
  - **Targeted training improved the history policy's braking** (27 to 39% slid off before, 4 to 7% now), but did not fix it; see the touch-down bug below for why this first looked like landing short.
  - **The fixed-values baseline got much stronger** in the random test (70 to 75% before, 86 to 96% now). A precise landing and a short stop leave enough of the 1 m box to absorb the error. Adaptation still matters in the hard case (25% fixed against 100% online), so the demo should show the hard case, and a paper table should report hard cases separately.


**The history policy's short landings were a touch-down detection bug** (2026-11-25). A new diagnostic in `run_box_jump` records which feet touch first and where (`touchdown_contact`, `touchdown_feet` in the saved results).

- **What happened:** in the hard case, a hind foot of the robust history policy scraped the take-off box's edge just after lift-off in 41% of jumps with online values and 71% with true values. The command counted any foot contact in flight as the touch-down. So over the gap:
  - the phase switched to landed, and the commanded forward speed dropped to 0 in mid-air;
  - in training, the speed-after-landing penalty applied in flight after a scrape.
- **Every failure** had this signature: one hind foot (RL) in contact at 0.08 m before to 0.0 m past the edge, the trunk 0.2 to 0.3 m past the edge, the front feet 0.4 to 0.7 m above the box tops. The robust no-history policy scraped in 2% of jumps.
- **Fix:** a foot in contact ends the flight only if it is more than 5 cm past the edge (`JumpCommandCfg.touchdown_past_edge`). `tests/test_box_jump.py` checks that feet on the take-off box keep the phase at flight.
- **Where the no-history robust policy touches down:** hind feet first in 96 to 98% of jumps, at 0.48 to 0.51 m past the edge. That is the landing box's front corner, since the box starts at 0.5 m. The planner aims the trunk 0.05 m past the start of the box (`front_margin`), and the hind feet trail it by a few centimetres.

**The braking fit was unstable; calibration now adds a run with the demo's planner** (2026-11-25).

- **Symptom:** refitting the same robust no-history policy gave a braking efficiency of 0.91, then 0.48, then 0.39. With 0.48 the tracking planner aimed the trunk at 0.37 to 0.41 m past the edge in the hard case, before the box (it starts at 0.5 m). The robot still succeeded only because it flew further than planned.
- **Cause:** calibration runs the grid planner, whose run-ups are slow: landings at 1.55 to 2.1 m/s. The tracking MPPI lands at 2.4 to 2.9 m/s in the hard case, so the fit extrapolated, and its efficiency was barely constrained.
- **The policy's real stops hardly depend on friction.** For the robust no-history policy at about 2.7 m/s, the 80th percentile of stop distance is 0.22 to 0.27 m whether friction × gravity is 2 or 13 (1,024-robot grid run). The landing impact takes most of the speed. Every fit on the slow data predicted 0.47 to 0.73 m there.
- **Fix:** `fit_jump_model` now does two runs:
  1. the grid-planner run, which fits everything;
  2. a second run with the tracking MPPI, using the first fit, the true values and a late change (1.0 m before the edge, `--braking-change-before`).
  
  Braking is fitted on the stops of both, covering landings at 1.6 to 2.8 m/s. `--save-raw` keeps both runs' outcomes.
- **Result:** two refits gave impact 1.41 and 1.26 m/s, efficiency 4.0 and 2.6. For a 3 m/s landing at friction 0.5 and gravity 7, they predict 0.28 and 0.34 m, against a real 80th percentile of 0.27 m (the old fits predicted 0.54 to 1.01 m). The planner now aims 0.64 to 0.66 m past the edge in the hard case, inside the box, and the robot lands at 0.57 m (99 to 100% success with online or true values).

**Final numbers for the robust no-history policy** (2026-11-25, touch-down fix and two-run calibration; `logs/mppi/final_robust.txt`):

| Test | Fixed values | Online estimates | True values |
|---|---|---|---|
| Adaptation test, change 2.5 / 1.5 / 1.0 / 0.5 m before the edge | 84 / 81 / 78 / 86% | 100 / 100 / 100 / 93% | 100 / 100 / 100 / 86% |
| Hard case (gravity 7, friction 0.5, 1.0 m), 256 robots | 18% | **100%** | 100% |
| Grid: gravity 6.5 to 12.5, friction 0.35 to 1.0, change 1.0 m, 1,024 robots | 75% | **100%** | 99.9% |

- **Grid** (`logs/mppi/box_jump_grid_robust_final.png`): with fixed values, success falls only at low gravity. From 6.5 to 8 it is 24 to 58%, lowest on slippery ground; the robot flies too far and slides off. At high gravity the fixed planner still succeeds: the robot falls short, and this policy climbs onto the box from a short landing.
- **For a stronger demo**, the box could shrink or gravity could go lower; the failure region of fixed values is all at low gravity. cpw to decide.
- **Video:** `logs/mppi/box_jump_late_change_robust_final_rows.mp4`.

**The robust history policy: braking with a heavy tail** (2026-11-25).

- **Most of its stops are as short as the no-history policy's** (median 0.2 to 0.3 m). But in 4 to 20% of hard cases it keeps running after touch-down: 1 to 3 m at 1.5 to 2.2 m/s for 0.2 to 0.5 s, then off the far end. Its forward speed does not drop after the stop command, whereas successful robots are below 1 m/s within 0.1 to 0.2 s.
- **How often depends on the plan.** It happens more after faster or higher jumps. In calibration, 10.9% of jumps with take-off vz above 1.7 m/s slid off, against 0% below. The no-history policy slid off 0% at every height.
- **With the two-run calibration it does worse in the hard case:** 78% online and 85% true, against 95% and 93% with the earlier calibration. The new braking fit sees little effect of speed, so the planner keeps 3.1 m/s and jumps higher (vz command 1.34 against 1.15). The earlier fit happened to overstate the effect of speed, which slowed the run-up.
- **Planner-side fixes do not help**, because the tail is the policy's:
  - a larger front margin (0.15 or 0.25 m): 96 / 93-94%;
  - a 10x stronger preference for low jumps (`vz_cost` 0.3): 77 / 78%;
  - counting slide-offs as censored stops in the braking fit: they are 4% of the data, below the 80th percentile, so the fit barely moves.
- **Fine-tunes from `model_7999.pt`** (2,000 iterations each): one with the touch-down fix only, one also with `speed_after_landing` at -6 instead of -2. Results below.

**Fine-tune results** (hard case, 512 robots, two-run calibration; success with online / true values; stop distance from touch-down):

| History policy | Calibration jumps that did not stop on the box | Hard case | Off the far end | Stop, median / 95th pct (online) |
|---|---|---|---|---|
| Robust, `model_7999.pt` | 4.6% | 78.3 / 84.6% | 20.5 / 14.6% | 0.48 / 1.54 m |
| + touch-down fix, 2,000 iterations (`2026-11-25_04-45-24_touchdown_fix/model_9998.pt`) | 9.0% | 88.7 / 95.3% | 11.3 / 4.7% | 0.34 / 1.35 m |
| + touch-down fix and stop penalty -6, 2,000 iterations (`2026-11-25_04-50-24_stop6/model_9998.pt`) | 1.4% | **95.5 / 92.8%** | 4.5 / 7.2% | 0.46 / 0.75 m |
| No-history robust, for reference | 0.0% | 100 / 100% | 0 / 0% | 0.28 / 0.47 m |

- **The stronger stop penalty shortened the tail** (95th percentile 1.54 to 0.75 m) but lengthened the median stop. 5 to 7% still slide off.
- **The touch-down-fix fine-tune tracks take-off vz worse:** calibration R^2 0.32, against 0.72 before.
- **Why the history policy stops worse:** the no-history policy takes 1.3 to 1.5 m/s off at the landing impact itself (fitted impact speed), presumably by pressing hard into the box, so it barely depends on friction. The history policy lands softer (fitted impact 0 to 1.1 m/s) and then slides. At friction 0.5 and gravity 7, friction alone needs 1.2 m to stop from 2.9 m/s, longer than the box allows.
- **A reward that targets the impact** might teach it: for example, forward speed lost within 0.1 s of touch-down. Not tried.
- **The stop-penalty fine-tune is the final history policy here.**

**Final numbers for the history policy** (stop-penalty fine-tune, recalibrated; `logs/mppi/final_history_robust.txt`):

| Test | Fixed values | Online estimates | True values |
|---|---|---|---|
| Adaptation test, change 2.5 / 1.5 / 1.0 / 0.5 m before the edge | 94 / 93 / 88 / 91% | 100 / 99 / 99 / 91% | 100 / 99 / 99 / 91% |
| Hard case (gravity 7, friction 0.5, 1.0 m), 256 robots | 30% | 91% | 92% |
| Grid: gravity 6.5 to 12.5, friction 0.35 to 1.0, change 1.0 m, 1,024 robots | 83% | 97.7% | 97.6% |

- **Recalibrating changed the hard-case result** from 95.5 / 92.8% (512 robots, first calibration) to 91.0 / 91.8% (256 robots). The calibration runs are not repeatable: the braking fit came out as impact 1.06 m/s with efficiency 3.4, then 0.28 m/s with 7.2. Their touch-down spread is also large: 0.22, then 0.29 m.
- **Every failure is the same:** a correct landing, then a slide off the far end. In the video `logs/mppi/box_jump_late_change_history_robust_final_rows.mp4`, the online row shows one.
- **Conclusion for now:** the no-history robust policy with online estimates is the method to show. The history policy does not need the estimators to be close to the true values (online about equals true), but its braking is weaker.

**One more try: reward the impact itself** (2026-11-25). New reward term `landing_brake`: once, 5 policy steps (0.1 s) after touch-down, the share of the touch-down forward speed shed since. The command now counts `landed_steps` for it. It is in the robust configs with weight 0, so it is off unless set.

- **Run:** fine-tuned the stop-penalty policy for 2,000 more iterations, weight 150 (`2026-11-25_05-41-14_brake150/model_11997.pt`). The reward rose only from 0.41 to 0.43 per episode.
- **Result: worse.** Hard case 85.9 / 91.2% (online / true), against 95.5 / 92.8%. In calibration 9.1% of jumps did not stop on the box, against 1.4%. Take-off vz tracking fell to R^2 0.38.
- **The median stop got shorter** (0.13 m) but the tail did not. The stop-penalty fine-tune stays the final history policy.

### 6.12 Steering: a landing box off to the side, and an agile policy

**Status:** `done` · 2026-11-26

A planner that only picks the run-up speed and the take-off has little to do once gravity and friction are known. To give MPPI a real planning problem, the landing box can now sit off the run-up's centre line, so the robot has to steer on the way.

- **Course:** `BoxJumpCourseCfg.pad_offset_y` moves the landing box sideways (`--pad-offset` in the planners); success checks the shifted box.
- **Command:** `JumpCommand.set_plan` takes an optional sideways speed and turn rate. Without them, the coach steers back to the centre line as before.
- **Task `Mjlab-BoxJump-Unitree-Go1-Agile`** (robust variant plus):
  - a 2 m wide run-up, starts up to ±0.6 m off the centre line and ±0.4 rad askew;
  - random sideways (±0.5 m/s) and turning (±0.6 rad/s) commands added to the coach's steering, each held 0.5 to 1.5 s; limits 0.8 m/s and 1.0 rad/s;
  - run-up speed 1.5 to 3.5 m/s, take-off vz 0.5 to 2.5 m/s.
- **First run** (3,000 iterations from the robust policy, `2026-11-26_14-50-17_agile/model_10998.pt`): it followed sideways commands but turned at about 0.6 rad/s whenever it was told to step sideways, lost top speed, and failed a 0.8 m gap.
- **Fix:** a stronger yaw-tracking reward for this task (weight 1.5 against 0.5, std 0.35 against 0.5), 5,000 more iterations: `2026-11-26_21-08-44_agile_yaw/model_15997.pt`, the policy used from here on. In training, 98.6% of episodes jumped and 93.5% ended on the box.
- **Limits:** a 1.0 rad/s turn command gives about 0.68 rad/s, and top speed is about 2.8 m/s against 3.45 for the robust policy. Neither has mattered so far: with true values the planner succeeds in 97 to 100% of the steering cases in 6.13 and 6.14.

### 6.13 MPPI with simulator rollouts

**Status:** `done` · 2026-11-28

`mppi/sim_mppi.py`. The planner scores each sampled plan by running it in a copy of the robot in MuJoCo Warp, driven by the jump policy itself. No model of the policy is fitted, so no calibration run is needed, and steering comes for free.

- **Plan:** 17 numbers per robot. Forward speed, sideways speed and turn rate at 5 knots over a 2 s horizon (linear in between), the take-off time, and the take-off vz.
- **Every re-plan (every 0.1 s of simulated time):**
  1. copy each robot's full state into its copies: joints, velocities, the policy's last actions, the command's phase and timers;
  2. set the copies' gravity and foot friction to the current belief: nominal, online estimates, or true values;
  3. roll every sampled plan out for 2 s through the policy, in one batched environment of robots × samples worlds.
- **Cost, geometry only:** distance of the trunk from the goal region (the landing box shrunk by 0.15 m) per second and at the end, 200 per second after a fall, speed left at the end inside the goal, and a small smoothness term on the knots.
- **Update, standard MPPI:** Gaussian noise around the mean plan, clipped to the command limits; sample 0 is the mean itself. Weights softmax(-(S - S_min) / λ), new mean = weighted sum of the samples, shifted forward in time before the next re-plan.
- **A first version was not standard** and was replaced at cpw's request: it rolled each plan out several times under perturbed physics, scored mean plus standard deviation, kept the best 10%, and mixed in uniform samples. On the steering case below it reached 47 / 75 / 72% (fixed / online / true, 32 robots) at about 2 s per re-plan; the standard version reaches 88 / 100 / 100% at about 1 s.

**Tuning: MPPI's own parameters only, one at a time** (gap 0.8 m, landing box 0.5 m to the side, gravity 7 and friction 0.3 changing 1.0 m before the edge, true values, 8 robots × 2 seeds; success). λ, horizon and noise were tried at the earlier, larger sample count (about 1.9 s per re-plan), then the sample count at λ 3:

| Parameter | Values tried (success) | Chosen |
|---|---|---|
| Temperature λ | 0.3 (63%), 1 (69%), 3 (100%), 10 (0%), 30 (0%) | 3 |
| Samples per robot | 256 (100%, 1.0 s), 512 (94%, 1.3 s), 2,048 (100%, 3.4 s) | 256 |
| Horizon | 1.5 s (75%), 2.0 s (100%), 2.5 s (94%) | 2.0 s |
| Noise scale | ×0.5 (0%), ×1 (100%), ×2 (81%) | ×1 |

- With λ 10 or more the weights are nearly uniform, so the new mean is close to the plain average of the samples; 75 to 100% of robots fell. With half the noise, 75 to 100% fell too.
- Re-plan times are for 8 robots on the RTX 5080. 32 robots take about 2 s.

**Harder cases with a sudden change 1.0 m before the edge** (gap 0.6 m, side 0.5 m, gravity 12, friction 0.3, 32 robots): fixed 72%, online 91%, true 94%. Video: `logs/mppi/sim_mppi_g12_rows.mp4`. Lower gravity did not make the fixed planner fail with this planner and policy: at gravity 7 it succeeded in 100% with gaps of 0.9 and 1.0 m and with the box 0.7 m to the side (8 robots each); higher gravity did. The gap between online and true values comes from the estimate: 31% of robots planned their take-off with gravity more than 10% off, because the change leaves well under a second to the take-off.

### 6.14 Constant physics, unlike nominal: the demo setting from 2026-11-29

**Status:** `done` · 2026-11-29

cpw clarified the setting: gravity and friction do not need to change mid-run. The robot is deployed in an environment whose gravity and friction differ from the nominal ones and stay the same from start to end. The fixed planner keeps assuming the nominal values; the online one estimates them on the run-up.

- **`--constant-physics`** (default in `sim_mppi`; `--no-constant-physics` restores the mid-run change): the episode starts at the given gravity and friction.
- **Sweep with the four-legged agile policy** (6.15; `2026-11-29_18-02-31_var10`). Gap 0.6 m, landing box 0.5 m to the side, 32 robots per cell; success with fixed / online / true values. Online uses the friction estimator with the 0.5 m/s slip threshold (below). Friction 0.3 is below the training range (0.35 to 1.2).

  | Friction \ gravity | 7 | 8.5 | 9.81 | 11 | 12 |
  |---|---|---|---|---|---|
  | 0.3 | 44 / **97** / 97 | 97 / 100 / 94 | 91 / 100 / 94 | 97 / 97 / 97 | 75 / 88 / 81 |
  | 0.6 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 97 / 94 / 81 | 50 / 91 / 59 |
  | 1.0 | 100 / 100 / 100 | 100 / 100 / 100 | 97 / 97 / 100 | 78 / 94 / 88 | 50 / 50 / 44 |

- **Estimates at take-off:** gravity within 2.1% of the true value on every robot; friction median 0.30, 0.59 and 0.77 to 0.86 for true 0.3, 0.6 and 1.0. Friction is a lower bound until a foot slips, so on high-friction ground some robots still read 0.5 to 0.6; it matters little there.
- **Where fixed values fail and online does not: low gravity on low friction.** At gravity 7 and friction 0.3 the fixed planner, assuming 9.81 and 1.0, jumps too hard and the robot flies or slides past the far end of the box (final x 7.1 to 8.4 m; a success stops near 6.35 m): 44%, against 97% online and with true values.
- **High gravity, friction 0.6 and above: at the policy's limit.** At gravity 11 and 12 even true values fail 12 to 56%: the robots jump short and end hanging on the box's near edge. Here online and true differ by up to 32 points either way (91 against 59%, gravity 12, friction 0.6), more than the estimates differ. Repeating two cells with another seed: gravity 12, friction 0.6 gave 56 / 75 / 66% (first run 50 / 91 / 59%), friction 1.0 gave 63 / 53 / 53% (50 / 50 / 44%). So these cells sit at 45 to 90% in every mode, with run-to-run noise of about 15 points, and no mode is reliably ahead.
- **Gap 0.5 m instead of 0.6 (2026-11-30), so the policy can make the high-gravity jumps.** Same course otherwise; 32 robots per run, fixed / online / true:

  | Gravity, friction | Gap 0.6 | Gap 0.5, seed 0 | Gap 0.5, seed 7 | Gap 0.5, both |
  |---|---|---|---|---|
  | 12, 0.3 | 75 / 88 / 81 | 94 / 94 / 97 | | |
  | 12, 0.6 | 50 / 91 / 59 | 91 / 97 / 94 | | |
  | 12, 1.0 | 50 / 50 / 44 | 66 / 94 / 94 | 88 / 94 / 97 | **77 / 94 / 95** |
  | 11, 1.0 | 78 / 94 / 88 | 100 / 100 / 100 | | |
  | 7, 0.3 | 44 / 97 / 97 | 59 / 84 / 94 | 53 / 100 / 100 | **56 / 92 / 97** |

  With true values every cell is at 94% or more, so the policy is no longer the limit, and fixed values now fail on both sides: at gravity 12 the robot jumps too weakly and ends hanging on the near edge (final x 5.8 to 5.9 m), at gravity 7 too hard and slides off the far end (7.2 to 7.4 m). The gravity-12 case is the weaker one: fixed values fail one robot in eight with one seed and one in three with the other. Why fixed values fail more at gravity 12 on friction 1.0 than on 0.3 or 0.6 is not known.
- **Video, high gravity:** `logs/mppi/sim_mppi_constant_g12_gap05_rows.mp4` (gravity 12, friction 1.0, gap 0.5 m). Fixed values: the robot jumps short and falls off the near edge; online and true values: it stops on the box. Robot 0, seed 2, in every row. The fixed row shows a failure picked out: fixed values mostly succeed, so the recording was repeated until this robot failed (fourth try). The online and true rows are first recordings.
- **Video:** `logs/mppi/sim_mppi_constant_g7_rows.mp4` (gravity 7, friction 0.3). Fixed values: the robot lands on the box and slides off its far end; online and true values: it stops on the box. One robot (robot 0, seed 2) in every row. The online and true rows are first recordings; the fixed row is the second, as the robot made it on the first.
- **What both videos draw** (re-recorded 2026-11-30): all 256 sampled rollouts of each re-plan, faded so that the plan shows through, and as the plan being followed the rollout of the updated plan (`SimMppi.predict`). Earlier videos drew 24 random samples and, as the plan, sample 0, which is the plan from before the update.
- **Landings sit just past the near edge, in every mode** (seen in the videos, 2026-11-30). The trunk stops at about 6.3 m on a box from 6.0 to 7.0 m, so at touch-down the front feet reach the top and the hind feet hit the box's front face; the robot then climbs up. True values do the same, so the estimates are not the cause. Two things put the landing there: the planner's cost is zero anywhere in the goal region (the box shrunk by `goal_margin` 0.15 m, so from 6.15 m), which gives no reason to jump deeper; and the policy was trained to land 0.05 to 0.3 m past the near edge (`landing_offset`). Next: `goal_margin` 0.35 (goal 6.35 to 6.65 m), which is one of MPPI's own parameters; it asks for a longer jump, so success at gravity 12 may drop.
- **Sample count, not re-checked on this course:** 256 samples per robot were chosen on the earlier steering case (gap 0.8 m, gravity 7, friction 0.3, three-legged policy), where 512 and 2,048 did no better (6.13). Each sample is a 17-number plan: 5 knots each of forward speed, sideways speed and turn rate over the 2 s horizon, the take-off time and the take-off vertical speed. The policy sees none of it directly, only the command interpolated at the current time. A check with 1,024 samples at gravity 12, friction 1.0 is planned alongside the `goal_margin` test.
- **Earlier results with the three-legged agile-yaw policy** (4 seeds × 8 robots): gravity 12, friction 0.3: 69 / 100 / 97%; gravity 7, friction 0.3, gap 0.8 m: 91 / 100 / 100%; video `logs/mppi/sim_mppi_constant_g12_rows.mp4`. Its partial sweep on this course (friction 0.3, and 0.5 at gravity 7 to 9.81) reached 100% in every mode except fixed at gravity 11 (97%) and 12 (72%), and true at 12 (97%): fixed values did not fail at gravity 7 with that policy.

**Friction estimate fixed: measured in the contact frame** (2026-11-29). In the video the online friction estimate jumped to 2.0, its upper clamp, right after landing.

- **Cause:** the hind feet hit the landing box's vertical face. The face pushes them horizontally, so in world axes the ratio of horizontal to vertical force was about 3.4, and the feet were not sliding, so the estimator took it as proof that friction is at least 3.4.
- **Fix:** `FrictionEstimator.update` takes the contact normals and splits force and foot velocity into normal and tangential parts. The planners read the normals from a second contact sensor (`feet_contact_normals`: each foot's strongest contact, in world axes). Without normals it assumes level ground, as before. A unit test checks a foot pressed against a wall.
- **Effect:** after landing the estimate stays at the true 0.3. Before take-off nothing changes, and the planner stops re-planning at take-off, so earlier results are unaffected.

**Friction estimate fixed: slip threshold 0.5 m/s** (2026-11-29). In the sweep the estimate at take-off had a median of 0.41 for a true 0.6 and 0.43 for 1.0.

- **Cause:** a foot counted as slipping when it moved faster than 0.15 m/s under load, and the estimate moved towards the force ratio of slipping feet. Feet that grip still move that fast at touch-down and while the foot sphere rolls, with forces well inside the friction cone, so the estimate was pulled down. On the run-up loaded feet move at 0.24 m/s on average even at friction 1.0.
- **Fix:** slip threshold 0.5 m/s. Measured on the run-up (32 robots, 2.5 m/s, no planner), median estimates go from 0.29 / 0.41 / 0.47 to 0.30 / 0.57 / 0.86 for true 0.3 / 0.6 / 1.0. Using the contact point's velocity instead of the foot centre's helped at 0.15 m/s (0.66 for 1.0) but made no difference at 0.5 m/s, so it was left out.

### 6.15 The robust and agile policies ran on three legs

**Status:** `fixed` · 2026-11-29

cpw noticed in the videos that the right hind leg looked lame. Measured over 64 robots running at 2 m/s on the run-up (`mppi/gait_stats.py`: share of time in contact, load and touch-downs per foot):

| Policy | Foot that never touches down |
|---|---|
| No history and history, 2026-11-24 (3,000 iterations) | none; all four step |
| Robust, no history, 2026-11-25 (8,000 iterations) | right hind: 0% contact, 0 N, thigh held at 1.9 rad against 1.5 on the left |
| Robust, history, 2026-11-25 | left hind |
| Agile and agile-yaw, fine-tuned from the robust one | right hind, inherited |

- **Cause:** the box-jump rewards have no gait term at all: no pose, air time, clearance or slip terms. Short runs still stepped with four legs; longer training with more randomization settled into a three-legged run, and nothing penalized it. Every result in 6.11 to 6.14 so far is from three-legged policies.
- **First try, failed:** fine-tuning the agile-yaw policy for 3,000 iterations with mjlab's `feet_air_time` reward (0.5 per foot while its swing lasts 0.05 to 0.5 s). It ran on a diagonal pair instead: the right hind still never landed (0.14 taps per second, 0.2 N), and the left front only tapped to restart its air time.
- **Second try, failed:** mjlab's Go1 velocity-task posture term (`variable_posture`, weight 1, the same tolerances) in the agile task, training from scratch for 10,000 iterations (`2026-11-29_16-34-53_pose`). At 3,000 iterations all four feet stepped, but the loads were already uneven: 48 to 51 N on the front right and hind left, 15 to 18 N on the other two. At 10,000 the right hind was up again: 1% contact, 0.9 N, 0.3 touch-downs per second; the left front 6% and 7 N. The pose term cannot see it, since the leg is held in its default pose, just never put down.
- **Fix:** Isaac Lab's Spot gait penalty, the variance across the four feet of their air and contact times (capped at 0.5 s), on the run-up only (`air_time_variance` in `box_jump/mdp/jump_terms.py`), with the pose term kept. A phase still under way counts with its length so far; otherwise a leg held up for good would be judged by its last, stale, swing. It reads 0.054 on the 10,000-iteration pose policy and 0.010 on its 3,000-iteration checkpoint. Two weights trained from scratch side by side; at 3,000 iterations −10 was even (25 to 28% contact, 31 to 41 N on every foot) and −30 less so (22 to 47 N), so −30 was stopped.
- **Result** (`2026-11-29_18-02-31_var10`, 10,000 iterations, now the agile policy): on the run-up every foot is in contact 22 to 31% of the time, carries 23 to 43 N and touches down 6.0 to 6.6 times per second; at 6,000 iterations it was 24 to 45 N, so it did not drift back to three legs. In training it jumps 99% of the time and lands on the box 93%, as the three-legged agile-yaw policy did.

### 6.16 A learned residual for the box-jump planner, as in Neural-Fly

**Status:** `adopted`, steps 1 to 4 done · 2026-12-01

**What was missing (cpw, 2026-12-01).** The box-jump results so far use a policy without history and two hand-written estimators that are told what changes: one for gravity, one for friction. Neither of the original plan's ways of adapting without knowing the kind of change is in the box jump: an online residual in the planner, and a policy with history (2.1). In the two-by-two table the current "online" mode is cell 3 with a known-type estimate, and cells 2 and 4 do not exist for the agile policy.

**Why the walking task's residual does not carry over.** It corrects the planar velocity model. Gravity acts on the jump through the flight time, which the planar velocity on the run-up does not show; the error appears after the jump.

**Decision (cpw): features learned offline, coefficients fitted online by least squares, as in Neural-Fly.** The link from the run-up to the jump is learned offline: the features are trained so that coefficients fitted on the run-up predict the residual in flight and on landing.

- **Residual:** at every policy step the real robot's state is copied into a twin with nominal physics, both take the same action, and the difference of their velocities after the step, divided by the step, is the acceleration the nominal simulator does not explain: 18 numbers, trunk linear and angular (world axes) and 12 joints.
- **Offline:** many robots, each under one condition, run and jump; a small network gives the feature matrix (18 × P).
- **Online:** the coefficients are fitted by ridge regression on every run-up step measured so far (`OnlineResidual` in `mppi/jump_residual.py`), the same fit the features are trained with. No forgetting yet: the physics is constant within a run.
- **In MPPI:** unchanged, except that after every rollout step each copy's velocity is corrected by features × coefficients × the step, the reverse of how the residual is measured, and the copy's observations are recomputed, so contacts and the policy respond to it (`SimMppi.step`). No mass matrix is needed.
- **Every input of the features exists in a simulated copy:** the state at the start of the step, the action, and the foot forces the nominal simulator computes during the step. The first version used the robot's measured foot forces instead, which a copy does not have once it has left the robot's state.
- **Friction and other limits** stay unobservable until they bind (a foot that grips moves the same at friction 0.3 and 1.0). The two hand-written estimators become the comparison that is told the kind of change.
- **Training conditions, first version:** gravity 7 to 12, friction 0.3 to 1.2, trunk mass ×0.8 to 1.35 (all inside the policy's training range), and the task's shift of the centre of mass. A pull on the trunk is held out as an unseen kind. Motor faults come later: the policy trained with torque limits ×0.8 to 1.1 only.
- **Steps:** 1. collect, check the signal; 2. train the features, check that run-up coefficients predict the jump; 3. add to the rollouts, compare predicted landings; 4. success table against the fixed, known-type and true-value planners.

**Step 1: the residual is clean** (`mppi/collect_jump_residual.py`; 512 robots, 5 s, random run-up speed 1.5 to 3.2 m/s, take-off point and take-off speed 0.6 to 2.5 m/s; one factor changed at a time):

| Changed | Trunk residual on the run-up | Matches |
|---|---|---|
| Nothing | 0: of 116,000 steps, 2 above 0.1 m/s^2 | the twin is exact |
| Gravity 7 to 12 | vertical 1.34 m/s^2 rms, horizontal 0.08 | 0.90 × (9.81 − g), R^2 0.98, 0.21 m/s^2 unexplained |
| Whole-robot mass ×0.92 to 1.14 | vertical 0.76 m/s^2 rms | 0.93 × (1/scale − 1) × (nominal acceleration + g), R^2 0.97, 0.12 unexplained |
| Friction 0.3 to 1.2 | above 0.5 m/s^2 in 29% of steps at friction 0.30 to 0.45, 17% at 0.45 to 0.6, 7% at 0.6 to 0.8, under 1% above 0.8 | appears only when feet slip |
| Trunk centre of mass, up to 3 cm | 0.52 m/s^2 and 5.9 rad/s^2 rms | |

- So the worry that contact would drown the residual did not hold: the twin starts every step from the real state, and one step is too short for contacts to diverge. The joint residual is about 8 rad/s^2 rms under a gravity change, against joint accelerations of about 180.
- Low friction does show on the run-up, because the feet slip in a quarter of the steps there; friction above 0.8 does not, and does not need to.
- **Found on the way: the planner's copies did not match the robot.** The task shifts every robot's trunk centre of mass at startup by up to 2.5 cm sideways and forward and 3 cm vertically (`base_com`), and evaluations kept that. The real robot and each of the planner's copies drew different shifts, so with identical gravity and friction a copy still differed from the robot by 0.7 m/s^2 and 9 rad/s^2 rms per step. Every `sim_mppi` result so far has this in all modes, the true-value one included, and every sampled rollout had its own shift. `make_env` now takes `nominal_com` to drop the shift; the twin uses it. Decided with cpw: the planner's copies now have the designed centre of mass (`SimMppi` sets `nominal_com`), and the robot keeps its random shift, as one more change the residual has to pick up. Earlier `sim_mppi` tables were made with shifted copies; step 4 reruns them.

**Step 2: coefficients fitted on the run-up predict the jump** (`mppi/learn_jump_residual.py`).

- **Data:** 2,048 robots × 3 episodes for training and 512 × 2 for testing, each episode under its own gravity (7 to 12), friction (0.3 to 1.2), trunk mass (×0.8 to 1.35, the whole robot ×0.92 to 1.14) and centre-of-mass shift (up to 3 cm).
- **Model:** residual = scale × F(x) a, with 11 coefficients. 8 features are a network's (two layers of 128, tanh; 57 inputs to an 18 × 8 matrix): joint positions, velocities in the trunk's frame, gravity's direction, the action, and the feet's contact forces in the nominal twin during the step. 3 are fixed: a constant acceleration of the trunk along each world axis, Neural-Fly's constant feature (added in step 3, see there). The trunk's residual is in the trunk's frame. Scales are the residual's usual size per output without the top 1%.
- **Training:** for each episode, ridge regression on the run-up gives the coefficients, and the loss is the error on the take-off, the flight and the first 0.8 s after touch-down (Huber, the trunk's outputs weighted 4 to 1 against a joint's). 4,000 Adam steps, 20 s.
- **Result on the 943 test episodes:** the trunk's velocity error built up over each part of the jump, rms over episodes, m/s:

  | Part, direction | Nominal simulator | One gravity-like coefficient | Learned, coefficients from the run-up | Learned, fitted on the jump itself |
  |---|---|---|---|---|
  | Take-off, vertical | 0.31 | 0.13 | 0.06 | 0.07 |
  | Flight, vertical | 0.55 | 0.27 | 0.09 | 0.09 |
  | Landing, vertical | 1.03 | 0.51 | 0.21 | 0.11 |
  | Landing, forward | 0.52 | 0.52 | 0.14 | 0.07 |
  | Landing, forward, friction below 0.5 | 0.97 | 0.97 | 0.21 | 0.11 |

- **The link from the run-up to the jump holds** up to the landing: coefficients from the run-up do as well as coefficients fitted on the jump itself through the flight, and leave about twice the error after touch-down.
- **Sliding after a low-friction landing is predicted from the run-up** (0.97 to 0.21 m/s), because the feet already slip there. This is the case the fixed planner fails at gravity 7, friction 0.3.
- **One gravity-like coefficient**, a constant acceleration along gravity fitted on the run-up, is the residual form of the hand-written gravity estimate. It leaves 0.27 m/s in flight here because a mass change looks like gravity in stance but not in flight; the learned features separate the two.
- **Scaled residuals are clipped at 30, not 8** (found in step 4, see there): at 8, about 5 m/s^2 forward, the clip cut the sliding itself. The table is with 30; the nominal column's landing rows are larger than in earlier versions of this table for the same reason.
- **Number of learned features:** 4 leave 0.22 m/s in flight; 8, 12 and 16 leave 0.10 to 0.11 (measured with the first version's inputs and no fixed features). 8 are used.
- **The twin's foot forces are the better input.** With the robot's measured forces of the step before (first version) the flight error was 0.11 m/s; with the twin's, 0.08.
- The per-step rms error says less: touch-down spikes dominate it.
- Model: `logs/mppi/jump_residual_features.pt` (not in git yet).

**Step 3: with the residual, the copies predict the landing as well as with the true gravity and friction, also under a pull no feature was trained on** (`mppi/check_jump_prediction.py`).

- **Test:** 512 robots under their own gravity and friction (same ranges) run fixed random plans. Every 0.2 s of the run-up each robot's state is copied into a simulated copy that is rolled out 2 s under the same plan, once per kind of copy. Compared with what the robot then does: where it lands along the course, and whether it is on the box at the end of the 2 s.
- **Kinds of copy:** nominal physics; the explicit estimates of gravity and friction so far (the "online" mode: told the kind of change); nominal physics plus the residual with the coefficients fitted so far; the true gravity and friction (and the true pull, where there is one).
- **Check at nominal physics:** every kind predicts the robot's path exactly (error 0.000 m), and the coefficients stay at 0.
- **Predictions made 0 to 0.6 s before take-off** (landing-point error rms, and how often the predicted outcome is the real one; 1,536 predictions per column, 768 for the pulls):

  | Kind of copy | Gravity, friction, mass and centre of mass | Gravity and friction only | Pull 20 N backward | Pull 25 N sideways |
  |---|---|---|---|---|
  | Nominal | 0.143 m, 81% | 0.134 m, 82% | 0.187 m, 57% | 0.097 m, 31% |
  | Explicit estimates | 0.098 m, 88% | 0.068 m, 93% | 0.182 m, 56% | 0.098 m, 30% |
  | Residual | 0.087 m, 90% | 0.080 m, 92% | 0.069 m, 91% | 0.091 m, 85% |
  | True values | 0.087 m, 90% | 0.001 m, 100% | 0.005 m, 100% | 0.020 m, 100% |

- **When more changes than the estimators are told about, the residual is ahead of them and level with the true gravity and friction.** The mass change reads as gravity to the explicit estimate: its gravity error is 0.66 m/s^2 rms, against 0.05 without the mass change.
- **When only gravity and friction change, the explicit estimates are ahead** (0.068 against 0.080 m), most at friction below 0.5 (0.053 against 0.085 m). There the estimator's model is exactly right, and a friction limit is not linear in any coefficient.
- **A pull is a kind of change nothing was trained on, and the explicit estimates cannot express it:** they predict like the nominal copies. The residual picks it up from the run-up. Sideways, where the landing point along the course says little, its copy ends 0.43 m (median) from where the robot does, against 1.17 m for the nominal copy.
- **This needed the three fixed features.** With the 8 learned features alone the residual was worse than nominal under the backward pull (0.26 against 0.17 m, outcome right 46% against 57%) and no better sideways (29% against 35%): features learned from gravity, friction, mass and centre-of-mass changes cannot express a horizontal force in flight. So the learned features cover the kinds they were trained on, and the fixed ones a steady push of any kind. On the trained kinds the fixed features change little (0.079 to 0.076 m and 0.082 to 0.072 m, both with the clip at 8).
- **The residual's error on the trained kinds is 0.08 to 0.09 m either way:** a floor of its own. Part of it is traced in step 4 (the slide after a low-friction landing).
- **Predictions that said "on the box" when the robot was not** (0 to 0.3 s before take-off, all four changed, of 209): nominal 69, explicit 32, residual 34, true gravity and friction 26.
- **Correcting the trunk alone** (6 of the 18 outputs) predicts as well (0.084 against 0.079 m, without the fixed features). All 18 are kept.
- **Correcting positions too** (the displacement the same acceleration gives over a step, (n + 1) / (2 n) a dt^2 for n physics steps; R^2 0.92 to 0.96 against the measured position gap) changed nothing measurable and was dropped.
- Repeating a run moves these numbers by about 0.005 m.
- **Cost:** 1.63 s per re-plan against 1.38 s (16 robots × 256 samples), 18% more.

**Found on the way: every rollout's first action came from a stale observation.** `SimMppi.rollout` started from the observation the environment had cached at the end of the previous rollout, 2 s into another future, not from the state just loaded: the two differed by up to 14 in observation units. One policy step of a wrong action at the start of every rollout, in every mode of every `sim_mppi` result so far. `SimMppi.load` now recomputes the observations; they then equal the robot's exactly. Step 4 reruns the earlier tables with this fix as well.

**Step 4: the residual planner lands about as often as the one with explicit estimates, without being told what changed** (`sim_mppi --modes nominal online residual oracle`; gap 0.5 m, box 0.5 m to the side, 2 seeds × 32 robots per cell, both fixes in).

| Condition | Fixed (nominal) | Explicit estimates | Residual | True values |
|---|---|---|---|---|
| Gravity 7, friction 0.3 | 56% | 97% | 95% | 95% |
| Gravity 12, friction 1.0 | 75% | 89% | 95% | 92% |
| Gravity 7, friction 0.3, trunk mass ×0.8 to 1.35 | 58% | 95% | 89% | 94% |
| Gravity 12, friction 1.0, trunk mass ×0.8 to 1.35 | 80% | 91% | 89% | 94% |
| Gravity 7 to 12, friction 0.3 to 1.2, trunk mass ×0.8 to 1.35 | 97% | 100% | 100% | 100% |
| Nominal (9.81, 1.0) | 100% | 100% | 100% | 100% |
| The first four pooled (256 each) | 67% | 93% | 92% | 94% |

- **All three adaptive planners are far above the fixed one and within a few points of each other.** One cell is 64 robots, so about 4 points of noise at 90%.
- **The mass change does not separate the planners:** ×0.92 to 1.14 on the whole robot is too little to make the explicit estimates fail, though it does worsen their predictions (step 3).
- **The two fixes barely moved the earlier numbers** (6.14: 56 / 92 / 97% and 77 / 94 / 95% for fixed / explicit / true at the first two rows).
- **Under a pull on the trunk, a kind of change no feature was trained on and no estimator is told about, the residual planner matches the one that knows the pull** (nominal gravity and friction, same course, 64 robots per cell; the true-value planner's copies have the pull):

  | Pull | Fixed (nominal) | Explicit estimates | Residual | True values |
  |---|---|---|---|---|
  | 12 N backward | 72% | 67% | 97% | 91% |
  | 9 N sideways | 73% | 75% | 91% | 89% |
  | 12 N sideways | 59% | 50% | 72% | 70% |
  | Pooled (192 each) | 68% | 64% | 86% | 83% |

- The explicit estimates do no better than fixed values there: neither gravity nor friction changed.
- **Pull strength had to be found:** 6 N in any direction and 12 N forward leave every planner at 91 to 100% (32 robots); 20 N backward and 25 N sideways defeat all of them, the one that knows the pull too (0 to 9%). The policy never trained with a pull.
- `sim_mppi` takes `--pull` for a constant force on the trunk and `--trunk-mass`.

**The clip on the residual hid the slide after a low-friction landing** (cpw asked for the residual's weakness at low friction to be traced first).

- **Symptom:** with the clip at 8 the residual planner landed 84% at gravity 7, friction 0.3, against 97% with explicit estimates, and its failures ended past the far end of the box (7.1 to 7.4 m on a box to 7.0 m). The landing point was predicted without bias; the slide after it was 0.07 m too short on average at friction 0.3 to 0.5 (nominal copies: 0.10 m too short; explicit: 0.00). At friction above 0.5 the residual and the explicit estimates predict the slide equally well.
- **Cause 1, fixed: scaled residuals were clipped at 8** to keep touch-down spikes out of the fit: 5 m/s^2 forward. But a foot sliding at friction 0.3 where the nominal simulator has 1.0 is a residual of 0.7 g, 5 to 8 m/s^2, and more under the load of a landing: 5% of the landing steps below friction 0.5 were beyond the clip (99th percentile 17.6 scaled units, against 4.1 above friction 0.8). The clip removed 27% of the velocity the slide builds up. It is now 30, which leaves 0.2% of those steps beyond it.
- **Effect:** predicted one step at a time the features now give 91% of that velocity (69% before). In the planner: gravity 7, friction 0.3 goes from 84% to 95%, and the 12 N backward pull from 84% to 97%; the other cells stay within noise (tables above are with the clip at 30). The landing-point error rises a little (0.076 to 0.087 m and 0.072 to 0.080 m in step 3's table).
- **Cause 2, structural, still there:** rolled out, the residual copy still slides 0.05 m too short at friction 0.3 to 0.5. The copy's friction is 1.0, so while it slides the simulator brakes it at about 9.8 m/s^2 where the robot brakes at about 2.9, and the residual has to give back the 6.9 between: a 10% error in the correction is a 25% error in the braking, and once the copy has slowed its feet grip and it leaves the sliding state. The explicit estimate changes the simulator's friction itself and has none of this.
- **If friction below 0.5 matters more later:** use the explicit friction estimate in the copies and in the twin and let the residual carry the rest (friction is a parameter the simulator already has). Not done: at 95% against 97% it is not needed now.

**Where this leaves the method.**

- The residual planner is the first box-jump planner that is not told what changed: one model, 11 coefficients fitted on the run-up, covers gravity, friction, mass, centre of mass and a steady pull.
- Against explicit estimates it is level on the changes those estimate, and well ahead on a change they cannot express.
- It still uses the simulator's full state (the twin starts from it) and the twin itself; so does every `sim_mppi` mode.
- **Open:** the slide after a low-friction landing is still predicted 0.05 m short; the fit has no forgetting, so a change in the middle of a run is not followed yet; motor faults and a policy with history (cells 2 and 4 of 2.1) are not done.


### 6.17 The first policy with history on the box jump: no gain, and a weaker jumper

**Status:** `measured`, first version · 2026-12-02

**What was run.** Task `Mjlab-BoxJump-Unitree-Go1-Agile-History`: the agile task with 25 steps (0.5 s) of history on every actor input except the command and the course (1207 inputs instead of 55), same seed, network, 4096 robots and 10,000 iterations (1 h 35 min). Checkpoint `logs/rsl_rl/go1_box_jump_agile_history/2026-12-02_11-11-52_hist25/model_9999.pt`. Residual data were collected again with this policy and the features retrained (`logs/mppi/jump_residual_features_history.pt`). Then the same cells as 6.16: gap 0.5 m, box 0.5 m to the side, 2 seeds × 32 robots, four planners.

**Training.** It learned more slowly and ended slightly lower: 72% of episodes on the box after 2,000 iterations against 86%, 87% against 90% at the end (mean reward 16.0 against 17.8).

**The copies are right.** With the true gravity and friction (and the true pull) in the copies, the landing point of this policy is predicted to 0.001 to 0.006 m rms, with and without a 12 N backward pull (`mppi/check_jump_prediction.py`, 256 robots). So the numbers below are the policy's, not an error in copying its history (5.4).

**Success, %** (fixed / explicit / residual / true; no history → history):

| Condition | No history | History |
|---|---|---|
| Gravity 7, friction 0.3 | 56 / 97 / 95 / 95 | 61 / 100 / 100 / 100 |
| Gravity 12, friction 1.0 | 75 / 89 / 95 / 92 | 25 / 72 / 75 / 72 |
| Gravity 7, friction 0.3, mass | 58 / 95 / 89 / 94 | 64 / 100 / 100 / 100 |
| Gravity 12, friction 1.0, mass | 80 / 91 / 89 / 94 | 42 / 72 / 70 / 81 |
| **These four pooled** | **67 / 93 / 92 / 94** | **48 / 86 / 86 / 88** |
| All random, mass | 97 / 100 / 100 / 100 | 81 / 91 / 91 / 89 |
| Nominal | 100 / 100 / 100 / 100 | 91 / 84 / 84 / 92 |
| 12 N backward pull | 72 / 67 / 97 / 91 | 16 / 11 / 0 / 0 |
| 9 N sideways pull | 73 / 75 / 91 / 89 | 81 / 75 / 86 / 84 |
| 12 N sideways pull | 59 / 50 / 72 / 70 | 44 / 50 / 81 / 83 |
| Two sideways pulls pooled | 66 / 63 / 81 / 80 | 63 / 63 / 84 / 84 |

**What it shows.**

- **Question 2, does history adapt by itself: not in this version.** With a fixed planner the policy with history is below the one without (48% against 67%).
- **It is not a clean test of adaptation.** The policy with history is the weaker jumper at nominal dynamics too (84 to 92% against 100%). The loss is where the jump needs the most: gravity 12 and the backward pull. At gravity 7, friction 0.3 it is level or better.
- **The planner's adaptation carries over to a second policy** with only the features retrained: 48% to 86%, again level with the true values; 63% to 84% on sideways pulls.
- **Question 3, do they add up: not yet.** History plus residual (86%) is below no history plus residual (92%), 6 points, about two standard errors with 256 robots each.
- **Backward pull:** the policy with history rarely reaches the box. The planners that model the pull then land short without falling (0% success, 6 to 8% fell), while the fixed planner tries and falls (16% success, 52% fell).
- **Noise:** the evaluation ran twice by mistake, at the same seeds. Cells of 32 robots differed between the two runs by up to 13 points, and by 28 in one (explicit estimates under the backward pull), so the simulation is not repeatable at a fixed seed and single cells should not be compared. The table is the run that finished last in each cell.

**Open (for cpw to pick).** A policy with history that jumps as well as the one without at nominal dynamics is needed before the two-by-two comparison says anything about adaptation. Options: train longer; a dedicated history encoder (a 1-D convolution over time, or an RMA-style adaptation module trained against the critic's true gravity and friction) instead of 1207 flat inputs to the same MLP; shorter history.

### 6.18 Rapid motor adaptation (RMA) for the jump policy

**Status:** `measured` · 2026-12-02

**Why (cpw, 2026-12-02).** The first policy with history fed 1207 flat inputs to the same MLP with no help in reading them, and ended as a weaker jumper (6.17). Most legged-robot work that adapts through history supervises the reading of the history with values that only training has: teacher and student (Lee et al. 2020; Miki et al. 2022), RMA (Kumar et al. 2021; also used in Extreme Parkour), or an estimator trained alongside the policy (Ji et al. 2022; Walk These Ways; DreamWaQ). cpw chose RMA.

**What is built** (`src/mjlab/tasks/box_jump/rma.py`, as in the paper unless said):

- **Phase 1, PPO.** The base policy sees the same 55 current observations as the policy without history, plus a latent of 8 numbers. An encoder (MLP, 256 and 128 units) produces the latent from the true values of what the task randomizes, 42 numbers: gravity, foot friction, trunk mass, trunk centre of mass, and every motor's stiffness, damping and torque limit. Base policy and encoder are trained together. Task `Mjlab-BoxJump-Unitree-Go1-Agile-Rma-Teacher`; reward, critic, randomization, seed, robots and iterations as for the other two policies.
- **Phase 2, regression** (`mppi/train_jump_adaptation.py`). An adaptation module estimates the latent from the last 25 steps (0.5 s, the paper's span) of what the robot senses and does, 48 numbers per step: each step embedded to 32 numbers, three 1-D convolutions over time, one linear layer. The robots are driven by the policy with the estimated latent, and the estimate is regressed on the encoder's latent at the same step. Only the module is trained. The paper's first convolution (kernel 8, stride 4, for 50 steps) is 5 and 2 here, for 25 steps.
- **Deployed:** base policy plus adaptation module, task `Mjlab-BoxJump-Unitree-Go1-Agile-Rma`. The module runs at every policy step (the paper runs it at a tenth of the policy's rate on the robot's computer).
- **In the planner:** nothing new. The copies already receive every history buffer (5.4); checked for this task, a copy's observations equal the robot's to 7e-5.

**What to read from it.**

- Phase 1 is itself the test of whether knowing the dynamics helps this policy: if the teacher does not jump better than the policy without history, the adaptation module cannot.
- The latent is trained against gravity, friction, mass and motor values. This level is therefore told, in training, which kinds of change exist, like the planner's explicit estimates and unlike its residual. A pull is outside what it was trained on.
- The two-by-two table's policy axis becomes "no adaptation module / adaptation module" instead of "history off / on".

**Phase 1 (teacher).** Run `logs/rsl_rl/go1_box_jump_agile_rma/2026-12-02_16-13-49_rma_teacher`, 10,000 iterations, 1 h 28 min. Last 200 iterations, against the policy without history and the flat-history policy: episodes on the box 90.9% (90.4%, 87.4%), mean reward 19.1 (17.8, 16.0), fell over 0.33 (0.41, 0.54). It learned as fast as the policy without history (86% after 2,000 iterations). On the training average, knowing the true values is worth little; the difference is in the corners (below).

**Phase 2 (adaptation module).** `uv run python -m mppi.train_jump_adaptation --checkpoint <teacher>/model_9999.pt`, 1,500 iterations of 24 steps with 4096 robots, 13 min; result `student.pt` in the teacher's folder. The module leaves 45% of the latent's variance unexplained (per latent: 24, 59, 70, 41, 44, 81, 19, 19%). The behaviour is the same anyway: with deterministic actions on the training distribution, 97.9% of episodes end on the box with the teacher's latent and 97.8% with the module's estimate. What the module does not recover has little effect on the actions.

**Evaluation.** Residual data collected again with the deployed policy and the features retrained (`logs/mppi/jump_residual_features_rma.pt`), then the cells of 6.16 and 6.17: gap 0.5 m, box 0.5 m to the side, 2 seeds × 32 robots, four planners. Success, % (fixed / explicit / residual / true):

| Condition | No history | RMA | Flat history |
|---|---|---|---|
| Gravity 7, friction 0.3 | 56 / 97 / 95 / 95 | 100 / 95 / 100 / 100 | 61 / 100 / 100 / 100 |
| Gravity 12, friction 1.0 | 75 / 89 / 95 / 92 | 72 / 91 / 86 / 89 | 25 / 72 / 75 / 72 |
| Gravity 7, friction 0.3, mass | 58 / 95 / 89 / 94 | 97 / 98 / 97 / 98 | 64 / 100 / 100 / 100 |
| Gravity 12, friction 1.0, mass | 80 / 91 / 89 / 94 | 89 / 94 / 86 / 86 | 42 / 72 / 70 / 81 |
| **These four pooled** | **67 / 93 / 92 / 94** | **89 / 95 / 92 / 93** | **48 / 86 / 86 / 88** |
| All random, mass | 97 / 100 / 100 / 100 | 86 / 83 / 89 / 89 | 81 / 91 / 91 / 89 |
| Nominal | 100 / 100 / 100 / 100 | 94 / 98 / 97 / 97 | 91 / 84 / 84 / 92 |
| 12 N backward pull | 72 / 67 / 97 / 91 | 86 / 84 / 94 / 97 | 16 / 11 / 0 / 0 |
| 9 N sideways pull | 73 / 75 / 91 / 89 | 69 / 67 / 88 / 88 | 81 / 75 / 86 / 84 |
| 12 N sideways pull | 59 / 50 / 72 / 70 | 47 / 52 / 75 / 83 | 44 / 50 / 81 / 83 |
| Two sideways pulls pooled | 66 / 63 / 81 / 80 | 58 / 59 / 81 / 85 | 63 / 63 / 84 / 84 |

**Ablation: the latent held fixed.** The same checkpoint with the latent set to the encoder's output for the design dynamics (gravity 9.81, friction 1, design mass, centre of mass and motors), fixed planner, same cells and seeds. Not in the repository; it was a wrapper around `mppi.sim_mppi` that replaced `RmaStudent.latent` with

```python
factors = torch.ones(1, 42)
factors[:, 3:6] = 0.0  # Centre-of-mass offset.
latent = self.factor_encoder(self.factor_normalizer(factors)).expand(batch, -1)
```

| Condition | Module's latent | Latent held fixed |
|---|---|---|
| Gravity 7, friction 0.3 | 100 | 2 |
| Gravity 12, friction 1.0 | 72 | 70 |
| Gravity 7, friction 0.3, mass | 97 | 5 |
| Gravity 12, friction 1.0, mass | 89 | 75 |
| These four pooled | 89 | 38 |
| Nominal | 94 | 94 |
| 12 N backward pull | 86 | 95 |

**What it shows.**

- **Question 2, does a policy adapt by itself through history: yes, for the kinds of change it was trained on.** With a fixed planner, 89% against 67% without history under changed gravity, friction and mass. All of the gain is at gravity 7 with friction 0.3 (100% and 97% against 56% and 58%); at gravity 12 there is none.
- **The adaptation module is the cause.** With the latent held fixed the policy almost never succeeds at gravity 7 and friction 0.3 (2% and 5%). The base policy depends on its latent, so it is not a robust policy that happens to cope.
- **It does not adapt to a pull.** Sideways pulls: 58% against 66% without history, within noise. Backward pull: the latent held fixed does no worse than the module's (95% against 86%). The latent was trained against gravity, friction, mass and motor values and has no way to express a pull.
- **Question 3, do the two levels add up: no, they overlap.** RMA with an adaptive planner reaches 92 to 95%, the same as an adaptive planner with the policy without history (92 to 94%), and 3 to 5 points above RMA alone. That gain is in one cell (gravity 12, friction 1.0: 72% to between 86% and 91%). Where both levels can adapt, either recovers most of the loss. Where only the planner's residual can (pulls), it does so under every policy: 81%, 81% and 84% on sideways pulls.
- **Cost.** At nominal dynamics 94 to 98% against 100%, and 83 to 89% against 97 to 100% on the cell with everything random. The RMA policy is the better one in the corners and slightly the worse one in the middle of the training range in this evaluation, although its training numbers are the best of the three.
- **Gravity 12 is the open cell.** The policy gains nothing there, and success stays near 90% with any planner and either policy.
- **Noise** as in 6.17: 64 robots per cell, runs not repeatable at a fixed seed. Differences under about 10 points in one cell mean nothing.

### 6.19 A compound change: the two levels add up

**Status:** `measured` · 2026-12-03

**Why.** In 6.18 the two levels overlap: on gravity, friction and mass either one recovers most of the loss, and on a pull only the planner does. No cell needed both. A change with one part the policy was trained on (gravity, friction) and one part it was not (a pull) could.

**What was run.** Gravity 7, friction 0.3, plus a constant pull on the trunk; both policies (no history, RMA), four planners, gap 0.5 m, box 0.5 m to the side, 32 robots per seed. The pulls are small on purpose: at gravity 7 and friction 0.3 the feet hold about 27 N in all, and an earlier run with a 20 N backward pull gave 0% for every planner, true values included.

Success, % (fixed / explicit / residual / true):

| Gravity 7, friction 0.3, plus | Runs per cell | No history | RMA |
|---|---|---|---|
| 8 N sideways | 128 (4 seeds) | 16 / 59 / 82 / 88 | 45 / 52 / 98 / 99 |
| 4 N sideways | 64 | 55 / 86 / 92 / 89 | 98 / 91 / 100 / 98 |
| 6 N backward | 64 | 98 / 95 / 97 / 95 | 100 / 97 / 97 / 100 |

**What it shows.**

- **With 8 N sideways the two levels add up.** Neither adapts: 16%. Policy only (RMA, fixed planner): 45%. Planner only (no history, residual): 82%. Both: 98%. The step from planner only to both is 16 points with 128 runs each, 4.3 standard errors, and the planner given the true values shows the same step (88% to 99%).
- **Each level takes the part it can.** The policy's latent covers gravity and friction and cannot express the pull (45% with a fixed planner, against 100% at gravity 7, friction 0.3 without the pull). The residual covers both parts under the policy without history, but not fully (82%, against 95% without the pull). With the RMA policy the residual has only the pull left.
- **Explicit estimates do not help the RMA policy here** (52% against 45% with a fixed planner): the policy already handles gravity and friction, and the estimators cannot express the pull.
- **4 N sideways is too small** to need the planner: RMA with a fixed planner reaches 98%.
- **6 N backward shows nothing:** every cell is at 95% or more, the baseline included. A backward pull offsets the overshoot that low gravity and friction cause.
- **This revises 6.18's answer to question 3:** the levels overlap on a change of one kind and add up on a compound change of which the policy was trained on one part. One compound condition so far.

**Sweep: is the step from "planner only" to "both" there elsewhere?** (2026-12-03, 64 runs per cell; fixed / explicit / residual / true.)

| Condition | No history | RMA | RMA minus no history, residual planner |
|---|---|---|---|
| Gravity 7, friction 0.3, 4 N sideways | 55 / 86 / 92 / 89 | 98 / 91 / 100 / 98 | +8 ± 3 |
| ... 6 N sideways | 22 / 81 / 89 / 92 | 95 / 84 / 98 / 98 | +9 ± 4 |
| ... 8 N sideways (128 runs) | 16 / 59 / 82 / 88 | 45 / 52 / 98 / 99 | +16 ± 4 |
| ... 10 N sideways | 5 / 20 / 80 / 78 | 0 / 5 / 97 / 94 | +17 ± 6 |
| Gravity 7, friction 0.3, mass, 8 N sideways | 16 / 67 / 94 / 92 | 53 / 59 / 95 / 100 | +2 ± 4 |
| Gravity 12, friction 1.0, 12 N sideways (control) | 30 / 45 / 78 / 56 | 28 / 55 / 88 / 89 | +9 ± 7 |

- **Over the pull sizes the step is there every time and grows with the pull.** With the residual planner the policy without history falls from 92% to 80% as the pull goes from 4 to 10 N; the RMA policy stays at 97% or more.
- **At 10 N the policy alone is at 0%** (RMA with a fixed planner), the planner alone at 80%, both at 97%: the plainest case that both are needed.
- **With a mass change added there is no step** (94% against 95%). The policy without history with the residual planner does better here than without the mass change (94% against 82%); the trunk is heavier on average, so the same pull is a smaller part of what the feet hold. Not checked further.
- **The control does not settle it.** At gravity 12 the RMA policy gains nothing by itself (6.18), so if the step comes from the policy taking the part it was trained on, there should be none here. With the residual planner the step is 9 ± 7 points, which is neither there nor absent; with the true values it is 33 points, because the policy without history does badly with that planner in this cell (56%, below its 78% with the residual). The explanation in "each level takes the part it can" above is therefore supported at gravity 7, friction 0.3 and open elsewhere.

**Videos** (`logs/mppi/`, two-by-two: rows no history and RMA, columns fixed and residual planner, one robot per panel, the cell's success rate in each label): `demo_g7_mu03_2x2.mp4` (gravity 7, friction 0.3), `demo_side12_2x2.mp4` (12 N sideways pull at nominal gravity and friction), `demo_g7_mu03_side8_2x2.mp4` (the compound change). Each panel was re-recorded at the next seed until its robot showed the outcome meant for that cell, so the panels are picked; the labels carry the rates.

### 6.20 RMA with the pull randomized in training

**Status:** `measured` · 2026-12-03

**Why.** cpw's question after 6.19: for this task, would randomizing more in training be enough by itself? The pull is the one change that 6.18 and 6.19 found the policy cannot handle, and it was never in training. If the policy is trained with it, is the planner's level still needed?

**What was run.** Tasks `Mjlab-BoxJump-Unitree-Go1-Agile-Rma-Pull-Teacher` and `...-Rma-Pull`: the RMA tasks of 6.18 plus a constant horizontal force on the trunk, drawn at each reset, any direction, 0 to 15 N (event `dr_pull`), seen by the critic and by the teacher's encoder (45 true values instead of 42). Same seed, 4096 robots, 10,000 iterations; 1 h 31 min. Run `logs/rsl_rl/go1_box_jump_agile_rma_pull/2026-12-03_18-58-02_rma_pull_teacher`, deployed policy `student.pt` next to it, residual features `logs/mppi/jump_residual_features_rma_pull.pt` (collected with this policy; the collection has no pull, as before). Evaluations drop every `dr_*` event, so a cell has only the pull that the cell names.

Training: 90.3% of episodes on the box over the last 50 iterations (RMA 91.2%). Phase 2: student 97.8% against teacher 97.9%; 41% of the latent's variance unexplained (RMA 45%).

Success, % (fixed / explicit / residual / true; 64 runs per cell, 128 for RMA and no history at 8 N):

| Condition | No history | RMA | RMA, pull in training |
|---|---|---|---|
| Gravity 7, friction 0.3, 8 N sideways | 16 / 59 / 82 / 88 | 45 / 52 / 98 / 99 | 100 / 98 / 84 / 100 |
| Gravity 7, friction 0.3, 10 N sideways | 5 / 20 / 80 / 78 | 0 / 5 / 97 / 94 | 98 / 98 / 86 / 100 |
| 9 N sideways | 73 / 75 / 91 / 89 | 69 / 67 / 88 / 88 | 84 / 80 / 77 / 84 |
| 12 N sideways | 59 / 50 / 72 / 70 | 47 / 52 / 75 / 83 | 69 / 66 / 84 / 77 |
| 12 N backward | 72 / 67 / 97 / 91 | 86 / 84 / 94 / 97 | 88 / 98 / 98 / 95 |
| Nominal | 100 / 100 / 100 / 100 | 94 / 98 / 97 / 97 | 88 / 92 / 97 / 91 |
| Gravity 7, friction 0.3 | 56 / 97 / 95 / 95 | 100 / 95 / 100 / 100 | 100 / 100 / 100 / 100 |
| Gravity 12, friction 1.0 | 75 / 89 / 95 / 92 | 72 / 91 / 86 / 89 | 72 / 81 / 83 / 77 |
| Gravity 7, friction 0.3, mass | 58 / 95 / 89 / 94 | 97 / 98 / 97 / 98 | 100 / 100 / 98 / 100 |
| Gravity 12, friction 1.0, mass | 80 / 91 / 89 / 94 | 89 / 94 / 86 / 86 | 80 / 89 / 83 / 84 |
| Gravity, friction, mass all random | 97 / 100 / 100 / 100 | 86 / 83 / 89 / 89 | 91 / 94 / 92 / 97 |

**What it shows.**

- **On the compound change, yes: training with the pull is enough.** With a fixed planner the policy goes from 45% to 100% at 8 N and from 0% to 98% at 10 N. The case of 6.19 where both levels were needed (policy alone 0%, planner alone 80%, both 97%) is solved by the policy alone once the pull is in its training.
- **There the residual planner now costs success:** 84% and 86% against 100% and 98% with the fixed planner (16 ± 5 and 12 ± 5 points). The planner given the true values does not (100%). A residual that corrects for a change the policy already handles is the likely cause; not checked.
- **On a pull at nominal gravity and friction, not fully.** Sideways, fixed planner: 84% at 9 N and 69% at 12 N, up from 69% and 47% (16 ± 7 and 22 ± 9 points), though both are inside the 0 to 15 N of training. At 12 N the residual planner still adds 16 ± 7 points (84%); at 9 N it does not (77%). 12 N backward: 88% alone, 98% with the residual planner (11 ± 4).
- **Gravity 12 is unchanged** (72% and 80% with a fixed planner), as expected: the pull has nothing to do with it.
- **Nominal with a fixed planner is 88%**, against 94% for RMA and 100% without history: each thing added to training has cost a few points here, though 88 against 94 is 6 ± 5 on 64 runs.

**Reading.** For a change that can be named and simulated in advance, randomizing it in training moves it from the planner's level to the policy's, and the two levels then overlap again as in 6.18. What 6.19 showed is therefore about changes that were not in training: the planner's level is what covers those. That holds for any policy, since some change is always left out, but it means the argument for two levels is "the planner covers what training did not anticipate", not "some changes need both in principle". Two things keep the planner useful even inside the trained range here: the 12 N pulls at nominal gravity (69% to 84%, 88% to 98%) and the nominal case (88% to 97%).

**Changes left out of this policy's training too** (2026-12-04; the pull-randomized policy only, 64 runs per cell; fixed / explicit / residual / true). Pulls above the 15 N of training, and vertical forces on the trunk, which training never had.

| Condition | Success, % | Residual minus fixed | True minus fixed |
|---|---|---|---|
| 20 N sideways | 47 / 50 / 36 / 62 | -11 ± 9 | +16 ± 9 |
| 20 N backward | 92 / 84 / 89 / 92 | -3 ± 5 | 0 ± 5 |
| Gravity 7, friction 0.3, 15 N downward | 95 / 100 / 98 / 98 | +3 ± 3 | +3 ± 3 |
| Gravity 7, friction 0.3, 15 N upward | 80 / 94 / 100 / 95 | +20 ± 5 | +16 ± 6 |

- **One of the four shows the planner covering what training left out:** with 15 N upward the policy alone is at 80% and every adapting planner brings it to 94% or more (residual 100%). An upward force on the trunk acts much like a gravity below the 7 of training, which is why the explicit gravity estimate helps too.
- **Two have no room:** the policy alone handles 20 N backward (92%) and 15 N downward (95%), though neither was in training.
- **One is covered by neither level:** at 20 N sideways the policy alone is at 47% and the residual planner at 36%; even the planner with the true pull reaches only 62%. Robots fall in 16 to 28% of runs here except with the true pull (9%).
- **So "the planner covers what training left out" holds in some cases and not in general.** It held for the pull under the RMA policy of 6.19 (0% to 97%) and for the upward force here; it did not for a 20 N sideways pull, where the residual did not help.

**Not done.** One seed per policy; why the sideways pull at nominal gravity stays hard while the compound cells at gravity 7 reach 98%; why the residual planner lowers success on the compound cells and at 20 N sideways; a motor fault.

### 6.21 A change mid run-up: success against how late it comes

**Status:** `measured` · 2026-12-04

**Why.** cpw's reason for adapting at both levels is that the robot then adapts faster, perhaps better. The test: gravity and friction change once during the run-up, a distance d before the edge; the later the change, the less time to adapt. Expected: the baseline that adapts at neither level fails at larger d than the method that adapts at both.

**What was run.** The run starts nominal and changes to gravity 7, friction 0.3 at d metres before the edge (`mppi.sim_mppi --no-constant-physics --change-before d`), d from 3.0 to 0.0 m. Policy without history and RMA policy, four planners, gap 0.5 m, box 0.5 m to the side, 2 seeds of 32 robots: 64 runs per cell. Both policies trained with such changes (probability 0.6, 0.5 to 3.5 m before the edge). Results in `logs/mppi/change_distance/`, figure `logs/mppi/change_distance.pdf` (`mppi/plot_change_distance.py`).

The planner's residual kept every measurement since the start with equal weight, which a change mid-run dilutes with what came before it. It now has a forgetting factor (`--residual-forgetting`, default 1: as before). These runs use 0.96, which remembers about 25 steps (0.5 s), the length of the RMA policy's history; set beforehand, not tuned.

**How much time d leaves.** Measured on one run (RMA, constant gravity 7 and friction 0.3): the robot runs at about 2.4 m/s before the jump, the planner stops re-planning 0.45 m before the edge (the jump is committed), and the feet leave the box about 0.2 m before the edge. So the planner has about (d - 0.45) / 2.4 s: 1.06 s at 3.0 m, 0.65 s at 2.0, 0.44 s at 1.5, 0.23 s at 1.0, 0.13 s at 0.75, none from 0.5 down. At 0.25 m the change comes during the push-off and at 0.0 m in flight.

Success, % (fixed / explicit / residual / true):

| d, m | No history | RMA |
|---|---|---|
| 3.0 | 83 / 92 / 86 / 98 | 98 / 98 / 97 / 98 |
| 2.0 | 72 / 88 / 80 / 98 | 98 / 97 / 100 / 100 |
| 1.5 | 73 / 92 / 70 / 100 | 97 / 98 / 98 / 91 |
| 1.0 | 66 / 78 / 64 / 94 | 92 / 95 / 86 / 94 |
| 0.75 | 73 / 72 / 73 / 84 | 75 / 72 / 69 / 81 |
| 0.5 | 77 / 88 / 88 / 86 | 84 / 81 / 77 / 83 |
| 0.25 | 94 / 94 / 92 / 86 | 95 / 94 / 94 / 92 |
| 0.0 | 100 / 98 / 100 / 100 | 98 / 97 / 94 / 100 |

**What it shows.**

- **Three regimes, set by when the jump is committed.** With 0.23 s or more before the commitment (d of 1.0 m and up) adapting pays: the baseline is at 66 to 83%, the RMA policy alone at 92 to 98%. With 0.13 s or less (d of 0.5 and 0.75 m) nothing recovers: every method is between 69 and 88%, and the RMA policy alone is 5 ± 5 points above the baseline over the two distances. After the commitment (0.25 and 0.0 m) the change does no harm: the baseline is at 94 and 100%.
- **What fails is a take-off in the changed physics,** not the flight or the landing in it: a change that comes in flight costs nothing.
- **The baseline does not fail "earlier".** It does not adapt, so the time left does not matter to it; it is low wherever the take-off is in the changed physics and recovers where it is not.
- **Both levels are not faster than the policy alone.** At every d the RMA policy with an adapting planner is within the noise of the RMA policy with the fixed planner (differences from -8 to +6 points, standard errors 2 to 8). The policy's level takes the whole gain here, as in 6.18: this change is one it was trained on.
- **The planner alone adapts as fast when told the true values** (94 to 100% for d of 1.0 m and up), and at 0.75 m it is the only thing above the baseline at all (84% against 73%, 11 ± 7). With its own explicit estimates it is slower: 78% at 1.0 m; its gravity estimate has reached 7.0 at the commitment for d of 1.0 m and up, and has not at 0.75 m (8.1 and 9.6).
- **The residual with forgetting barely adapts:** under the policy without history it is within 8 points of the baseline at every d (86 / 80 / 70 / 64% at 3.0 to 1.0 m), where it reached 95% with constant physics and no forgetting. Whether 25 steps is too short a memory or one second too little data either way is not known.

**Reading.** The hypothesis is not supported for this change. The time to adapt matters (the window just before the commitment is where every method drops), but the second level does not shorten it: the policy adapts within about 0.2 s by itself. This is 6.18's overlap again, seen in time. A change the policy cannot handle (a pull, 6.19) switched on mid-run is where the planner's speed would decide the outcome; that needs a residual that adapts within a second, which the one here does not.

**Not done.** Other forgetting factors; a pull or a compound change switched on mid-run; the commitment point measured over many runs (one here); more runs at 0.5 and 0.75 m, where the two seeds differed by up to 25 points in a cell.

### 6.22 Where the task is hard, and a tilted landing box

**Status:** `measured` · 2026-12-05

**Why.** After 6.21, what would show a gain from two levels is a change that alters what can be done, not only how to do it: the policy cannot cancel that, and the planner has to choose other commands. Two tests of whether the task has such a change.

**Gravity 12 with friction 0.3,** thought to be a part the policy cannot cancel plus a part it can. Constant physics, 64 runs per cell, fixed / explicit / residual / true: no history 92 / 97 / 94 / 94%, RMA 78 / 81 / 72 / 80%. The baseline is not hurt, so there is nothing to gain, and the RMA policy is 14 ± 6 points below it.

**The grid that this completes** (fixed planner, success %, 64 runs per cell; results in `logs/mppi/gravity_friction/` and 6.18):

| Gravity | No history, friction 1.0 | No history, friction 0.3 | RMA, friction 1.0 | RMA, friction 0.3 |
|---|---|---|---|---|
| 7 | 100 | 56 | 100 | 100 |
| 9.81 | 100 | 98 | 94 | 91 |
| 12 | 75 | 92 | 72 | 78 |

- **The baseline fails in one corner:** low gravity with low friction, where the jump is long and the landing cannot be stopped. Either alone is harmless (100% and 98%). At gravity 12 low friction helps (75% to 92%).
- **The RMA policy's gain is that corner** (56% to 100%). It gains nothing at gravity 12 and is a few points below the policy without history at nominal gravity.
- **On level boxes friction is not a limit by itself.** With one route and one jump, the planner also has nothing else to choose when a limit is passed. This is why the task does not show the gain.

**A tilted landing box** (cpw's idea, from a picture of an obstacle course with sloped steps). The course takes a tilt of the landing box about the course's axis (`pad_roll`, with `pad_pitch` for downhill), `mppi.sim_mppi --pad-roll`; a box offset to +y slopes down toward the centre line. On a slope of angle t a foot holds only if the friction is above tan t: 0.18 at 10 degrees, 0.27 at 15, 0.36 at 20. The planner needs no change: its rollouts run on the same terrain.

Probe: the policies as they are, never trained on a slope; nominal gravity; 32 runs per cell, one seed; fixed planner / planner told the true values. Results in `logs/mppi/tilt_probe/`.

| Tilt, degrees | Friction | No history | RMA |
|---|---|---|---|
| 10 | 1.0 | 100 / 97 | 100 / 88 |
| 10 | 0.3 | 50 / 78 | 69 / 62 |
| 15 | 1.0 | 94 / 94 | 91 / 94 |
| 15 | 0.3 | 0 / 6 | 0 / 38 |
| 20 | 1.0 | 91 / 84 | 81 / 75 |
| 20 | 0.3 | 0 / 0 | 0 / 0 |

- **On a slope, friction alone decides.** At friction 1.0 both policies still land at every tilt (81 to 100%) without having seen one. At friction 0.3 success falls with the tilt to nothing at 20 degrees, where the feet cannot hold at all. The failures slide off the low side.
- **Near the limit both levels are needed, in this probe:** at 15 degrees and friction 0.3, 0% with the fixed planner for either policy, 6% with the planner told the friction under the policy without history, 38% under the RMA policy (31 ± 10 points over the planner alone).
- **At 10 degrees and friction 0.3 the planner helps the policy without history** (50% to 78%) and not the RMA policy (69% and 62%).
- **A probe only:** one seed, 32 runs, policies that never trained on a slope, and only the planner told the true values, not one that estimates.

**Decision (cpw, 2026-12-05): the policies are not trained on a slope.** The tilted box is the change training did not anticipate, and the point to show is that the framework handles it as it is: a policy trained on slopes would cancel the change by itself and hide the gap to adapting at the policy level only. The planner knows the tilt as it knows the rest of the course (its rollouts run on the same terrain); the policy does not see it.

**The sweep** (policies as they are, nominal gravity, 64 runs per cell over two seeds; fixed / explicit / residual / true; results in `logs/mppi/tilt/`, figures by `mppi.plot_tilt`).

Against the tilt, at friction 0.3 (the feet cannot hold above 16.7 degrees):

| Tilt, degrees | No history | RMA |
|---|---|---|
| 0 | 97 / 100 / 100 / 98 | 97 / 92 / 89 / 91 |
| 5 | 100 / 100 / 100 / 98 | 88 / 91 / 92 / 83 |
| 10 | 50 / 83 / 58 / 86 | 55 / 72 / 55 / 59 |
| 12.5 | 12 / 48 / 9 / 39 | 31 / 52 / 28 / 48 |
| 15 | 0 / 6 / 0 / 5 | 6 / 44 / 3 / 38 |
| 17.5, 20 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

Against friction, at 15 degrees (the feet cannot hold below 0.27):

| Friction | No history | RMA |
|---|---|---|
| 1.0 | 97 / 97 / 98 / 98 | 86 / 83 / 83 / 88 |
| 0.7 | 94 / 97 / 95 / 97 | 88 / 64 / 81 / 86 |
| 0.5 | 78 / 89 / 86 / 88 | 70 / 67 / 61 / 55 |
| 0.4 | 36 / 66 / 22 / 70 | 55 / 53 / 44 / 61 |
| 0.35 | 3 / 16 / 6 / 22 | 27 / 41 / 14 / 59 |
| 0.3 | 0 / 6 / 0 / 5 | 6 / 44 / 3 / 38 |

- **The planner's adaptation is what handles the slope.** Under the policy without history, estimating friction lifts success from 50% to 83% at 10 degrees (33 ± 8 points), from 12% to 48% at 12.5 (36 ± 7), and from 36% to 66% at 15 degrees with friction 0.4. Its estimate is right where it matters (0.30 at takeoff for a true 0.3, 0.49 for 0.5).
- **Adapting at the policy only gains little:** 5 ± 9 points at 10 degrees, 19 ± 7 at 12.5, 6 ± 3 at 15. The RMA policy was trained to cancel low friction on level boxes; on a slope there is nothing for it to cancel with.
- **At the edge of what is possible, both levels are needed.** At 15 degrees and friction 0.3: neither 0%, policy only 6%, planner only 6%, both 44% (38 ± 7 points over either alone). At friction 0.35: 3 / 27 / 16 / 41%.
- **Away from the edge, both is not the best.** The planner alone is ahead at 10 degrees (83% against 72%, 11 ± 7) and at 15 degrees with friction 0.5 and above (89 to 97% against 64 to 83%). The RMA policy is 10 points below the policy without history on a tilted box even at friction 1.0, and with explicit estimates it loses more at friction 0.7 (88% fixed, 64% explicit, 86% true); the cause of that cell is not known.
- **The learned residual does not help here** (within noise of the fixed planner in every cell). Its features were learned on level boxes.
- **Above the limit nothing lands** (17.5 and 20 degrees at friction 0.3), as it must.

**What it supports.** A change training did not anticipate is handled at the planner level, not the policy level, and near the limit of what is possible the two levels together do what neither does alone. It does not support that both levels are better everywhere.

**Repeated, with the feet counted** (2026-12-06, `logs/mppi/tilt_feet/`, the same 48 runs again, now saving `feet_on`, see 6.23). Runs are not repeatable at a fixed seed, so the repeat is a second sample; cells moved by up to 12 points. Both sweeps pooled, 128 runs per cell, friction 0.3, explicit estimates, as neither / policy only / planner only / both:

| Tilt, degrees | Success, both sweeps (128) | Every foot on the box, repeat only (64) |
|---|---|---|
| 0 | 98 / 91 / 99 / 95 | 97 / 81 / 91 / 89 |
| 5 | 99 / 87 / 100 / 89 | 92 / 83 / 98 / 81 |
| 10 | 46 / 51 / 85 / 71 | 30 / 45 / 70 / 64 |
| 12.5 | 13 / 25 / 44 / 55 | 6 / 17 / 25 / 53 |
| 15 | 0 / 4 / 5 / 40 | 0 / 2 / 0 / 27 |
| 17.5, 20 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

- **The conclusions hold with twice the runs:** the planner alone gains 39 ± 5 points at 10 degrees and 31 ± 5 at 12.5; the policy alone 5 ± 6, 12 ± 5 and 4 ± 2 (10, 12.5, 15 degrees); at 15 degrees both reach 40% against 5% for the better single level (35 ± 5). At 10 degrees the planner alone stays ahead of both (14 ± 5).
- **They hold with the feet counted:** at friction 0.3 the two measures differ by 0 to 16 points and the order of the four methods is the same at every tilt (planner alone +40 ± 8 at 10 degrees; both 27% against 2% at 15 degrees). On a slippery box the robot slides onto it, so few landings are left hanging.
- **Against friction at 15 degrees the feet measure is not usable as it is:** at friction 1.0 success is 92 / 88 / 94 / 92% and every foot on the box 31 / 52 / 27 / 59%. The robot does not slide, so the hind feet stay on the near edge, as in 6.23, and the measure shows that and not the slope.
- **The RMA policy with explicit estimates is worse than with the fixed planner at friction 0.7** in both sweeps (71% against 85% pooled, 14 ± 5), and at 0.5 it is level (62% against 66%). The cause is still not known.
- **Figures:** `mppi.plot_tilt DIR [DIR ...] --measure success|feet_on` pools directories and prints the table; `logs/mppi/tilt_pooled_against_tilt.pdf`, `logs/mppi/tilt_feet_feet_on_against_tilt.pdf`.

**For the report:** success against tilt at friction 0.3 with explicit estimates is the figure; it reads the same under either measure, so the stricter one can be given in the text.

### 6.23 Jumps in a row, and what "success" has counted

**Status:** `probe` · 2026-12-05

**Why.** cpw asked whether the planner can take several boxes in a row, as DIAL-MPC does. DIAL-MPC samples joint targets and has no policy, so a sequence is a matter of its cost. Here MPPI samples the policy's commands, so it can do what the policy can: run, jump on a trigger, stop. A sequence without new training is then run, jump, stop, run, jump.

**What was added.** The course takes further landing boxes (`BoxJumpCourseCfg.next_pads`, each with its own gap, length, offset and tilt) and a landing stretch (`landing_length`): the near part of a box is for landing and stopping, and is what the policy and the planner are told of it; the rest is the run-up to the next box. The command keeps which jump the robot is on (`JumpCommand.stage`); `at_rest` and `next_jump` start the next run-up once the robot has stopped with every foot on the box. The planner's goal follows the jump, and its plan restarts. `mppi.sim_mppi --pad-length 4 --next-pad GAP LENGTH OFFSET ROLL --landing-length 1`. A course with one landing box behaves as before.

**Probe** (policy without history, fixed planner, nominal physics, level boxes; a 4 m box then a 1 m box, 32 runs): every robot lands on the first box, half go on, and every one that starts the second run-up lands on the second box (14 to 16 of 32 in three runs). So the second jump is not the problem.

**The half that do not go on hang off the first box by their hind feet.** The trunk touches down at the start of the box (0.13 m before it to 0.10 m past it), the front feet land on it, and the hind feet land on its near edge or miss it. The robot then rests with the trunk about 0.27 m past the start and the hind legs down the box's side, and cannot walk off.

**This is what "success" has counted in every result so far:** landed, with the trunk over the box and no more than 0.1 m under standing height. At nominal physics with the fixed planner the policy without history is at 100% by that measure and 44 to 47% with every foot on the box; the RMA policy 91% and 53% (32 runs each). The evaluations now also save `feet_on` (every foot over the box and no more than 5 cm under its top) and the feet's final positions.

**Where it comes from.** Training aims the trunk 0.05 to 0.3 m past the start of the box at touch-down and rewards the trunk being over the box; the planner's goal is for the trunk too.

**Two changes to the planner that did not fix it** (one run each):

- A goal margin of 0.3 m in place of 0.15: the touch-down point did not move (34% with every foot on).
- A cost per second landed with a foot hanging (`--w-feet 200`): the planner stops jumping, and most robots step into the gap and stand there, which the fall check (trunk more than 0.1 m under its start) does not catch.

**Open.** Whether the planner can reach deeper landings with a cost that asks for the feet at the end of the landing only, with standing in the gap counted as a fall; if not, the policy needs training with a deeper landing and a reward for the feet. The tilt sweep of 6.22 was repeated with `feet_on` recorded (`logs/mppi/tilt_feet/`): its conclusions are the same under either measure at friction 0.3, where the robot slides onto the box; at friction 1.0 the two measures are far apart (6.22).

**Two tilted boxes in a row** (2026-12-06, policy without history, nominal physics, friction 1.0; a 4 m box rolled 10 degrees, then a 1 m box rolled 10 degrees the other way; 32 runs): every robot lands on the first box and 38% on the second, with the fixed planner and with the explicit one alike (every foot on at the end: 22% and 25%). A repeat of the fixed planner's run with the same seed gave 44%, so runs are not reproducible run to run and a robot cannot be picked for a video from an earlier run. The loss is the same one as on level boxes (about half go on there): hind feet off the first box. One run that finishes both is recorded in `logs/mppi/seq_tilt/nh_roll10_seed2_nominal.mp4` (`--pad-roll 10 --next-pad 0.5 1.0 0.0 -10 --num-envs 1 --seed 2`; seed 1 stopped on the first box).

**Why the hind feet hang, and a planner setting that lands them** (2026-12-06). cpw asked why the robot cannot land cleanly. It is not the policy:

- *The policy lands where it is told.* With the training coach in place of the planner (nominal physics, gap 0.5 m, run-up 2.5 m/s, the coach's random steering off, 64 runs), aiming the trunk 0.1 m past the start of the box leaves every foot on it in 55% of runs; 0.2 m, 88%; 0.3 m, 92%; 0.4 to 0.7 m, 98 to 100%. The rearmost hind foot ends about 0.18 m behind the trunk. The deeper aims need a take-off speed of 1.9 to 2.5 m/s, and the policy follows it.
- *The planner does not choose the take-off speed.* Its cost is the trunk's distance from the box shrunk by 0.15 m; landing 0.1 m deeper changes the cost by about 1 and the temperature is 3. The take-off speed stays near the plan's starting value: 1.35 m/s at take-off (start 1.2), so the trunk rests 0.27 m into the box and the hind feet are on its edge. Started at 2.0 it takes off at 2.07.

Settings tried (policy without history, fixed planner, nominal physics, one 1 m box, 32 runs each; trunk success, every foot on): as it was 100%, 50%; goal margin 0.4 m 100%, 31%; margin 0.4 and temperature 1 81%, 59%; margin 0.4 and terminal weight 50, 78%, 59%; with 200, 81%, 69%; starting take-off speed 2.0 (`--start-vz`) 100%, 78%; 2.3, 100%, 91%; **2.0 with margin 0.4, 100%, 97%; and with terminal weight 20 too (`--start-vz 2.0 --goal-margin 0.4 --w-terminal 20`), 100%, 100%.** A sharper cost alone makes the planner miss the box in a fifth of the runs; the starting value does most of the work.

With that setting the two tilted boxes above go from 38% to 97% (every foot on, both boxes), and three 3 m boxes rolled 10, -10 and 10 degrees are landed on in 100%, 88% and 88% of 32 runs (`logs/mppi/seq_tilt/three_tilted_boxes_demo.mp4`, `--pad-length 3 --pad-roll 10 --next-pad 0.5 3 0 -10 --next-pad 0.5 3 0.5 10 --landing-length 1`).

**It is not a setting for changed physics.** A starting take-off speed of 2.0 alone, at gravity 7 and friction 0.3: the fixed planner jumps over the 1 m box in every run (0%, from 58%) and the explicit one is at 84% (from 98%); at gravity 12 both are at 100% (from 75% and 91%), with every foot on in 47% and 38%. So the starting take-off speed moves the main table's cells by more than the planner's adaptation does in some of them, which is the same weakness as the dependence on the re-planning period in 6.24: the planner's take-off speed is mostly where it started. The report's tables were run with the start at 1.2 and the margin at 0.15. Open: a cost that makes the planner choose the take-off speed at every gravity (it should not need a starting value to land deep), then the main table again.

**Shorter, steeper, and without the stop** (2026-12-06, the setting above, nominal physics, three boxes rolled +t, -t, +t, 32 runs; boxes landed on, first / second / third). The robot waited on each box because the next run-up started only once it had stood still for 0.5 s (`JumpCommand.at_rest`); `--pause 0` starts it as soon as every foot is on the box.

| Boxes | Pause 0.5 s | No pause |
|---|---|---|
| 3 m, 10 degrees | 100 / 88 / 88 | not run |
| 2.5 m, 20 degrees | 100 / 97 / 66 | 100 / 100 / 91 |
| 2 m, 20 degrees | 100 / 66 / 38 | 100 / 53 / 38 |
| 2 m, 15 degrees | 100 / 31 / 9 | not run |
| 1.5 m, 20 degrees | not run | 100 / 16 / 0 |

Going on without stopping is better, not worse, at 2.5 m; 2.5 m is the shortest box that works either way. Videos, one picked run each: `logs/mppi/seq_tilt/three_tilted_boxes_20deg_demo.mp4` (pause) and `norest_len2.5_roll20_seed2_nominal.mp4` (no pause, three boxes in about 7 s).

**Jumps in a row do not make the case for "both adapt"** (2026-12-06; gravity 7, friction 0.3, 10 N sideways, the deeper-landing setting, 32 runs; `logs/mppi/showcase/`). One 1 m box, fixed / residual planner: policy without history 0% / 91%, RMA 0% / 100%. Three level 2.5 m boxes with the pause, boxes landed on: without history 6 / 0 / 0 (fixed) and 81 / 31 / 9 (residual); RMA 6 / 0 / 0 and 100 / 47 / 16. The product of single-jump rates predicted 91% against 51% for three boxes; measured, both is at 16% and the planner alone at 9%, so at friction 0.3 stopping and starting again on a 2.5 m box fails for every combination. On one box the deeper-landing setting also narrows the step from planner only to both (91% to 100%; it was 80% to 97% in 6.19).

### 6.24 How long the planner takes, and how long it may take

**Status:** `measured` · 2026-12-06

**Why.** A comment on the preliminary report asks three things: that MPPI's compute time be well under the control rate (for example under 10 ms for 50 Hz control), that the planner and policy be tested on damages seen and not seen in training, and why a Go1 and not a Go2. cpw: no tests on a real robot are planned.

**How long a re-plan takes** (`mppi.sim_mppi`, one robot, RTX 5080 with nothing else on it):

| Planner | Per re-plan |
|---|---|
| 256 samples, 2 s horizon (as evaluated) | 0.73 s |
| 16 samples | 0.63 s |
| 1024 samples | 0.84 s |
| 256 samples, 1 s horizon | 0.36 s (the one robot did not land) |
| 256 samples, copies' physics step 0.01 s in place of 0.005 | 0.55 s |

- **The time is set by the rollout's length, not by the samples:** 100 policy steps one after the other, about 7 ms each, whatever the number of copies. With 32 robots at once a re-plan takes 2.1 s.
- **The budget is the re-plan period, not the control step.** The policy closes the 50 Hz loop; the planner sends commands every 0.1 s. So the planner is 7 times over its budget, not 70.
- **Every evaluation so far has the simulation wait for the planner.** No result before this section includes any planning time.

**What was added.** `mppi.sim_mppi --plan-delay d`: a plan comes into force d policy steps after the state it was computed from, the robot follows the plan before it until then, and the planner re-plans no more often than every d steps (one plan is computed at a time). With `--foresee-delay` (default) the rollouts first follow the plan in force for the d steps, so the plan is for when it arrives; `--no-foresee-delay` plans as if it applied at once. `mppi.plot_plan_delay` prints the tables and draws the figure (`logs/mppi/plan_delay.pdf`). Runs are in `logs/mppi/plan_delay/`.

**Success against the planning time** (64 runs per cell, gap 0.5 m; the delay foreseen):

| Time per plan, s | Nominal, no history, fixed | Gravity 7, friction 0.3, no history: fixed / explicit / residual | Same, RMA: fixed / explicit / residual |
|---|---|---|---|
| 0 | 100 | 58 / 98 / 94 | 100 / 100 / 95 |
| 0.02 | 100 | 52 / 100 / 95 | 100 / 98 / 100 |
| 0.04 | 100 | 62 / 98 / 98 | 98 / 97 / 97 |
| 0.06 | 100 | 67 / 97 / 98 | 94 / 98 / 98 |
| 0.10 | 100 | 77 / 92 / 94 | 100 / 98 / 100 |
| 0.14 | 100 | 89 / 100 / 100 | 100 / 100 / 100 |
| 0.20 | 72 | 98 / 98 / 98 | 100 / 98 / 100 |
| 0.30 | 6 | 50 / 41 / 30 | 47 / 30 / 31 |
| 0.50 | 3 | 2 / 3 / 5 | 25 / 28 / 30 |

Gravity 12, friction 1.0 (no history, fixed / explicit / residual): 75 / 91 / 86% with no delay, 72 / 81 / 89% at 0.10 s, 50 / 56 / 66% at 0.14 s.

Not foreseeing the delay (no history): nominal 100 / 97 / 52% at 0.04 / 0.10 / 0.20 s; gravity 7, friction 0.3: 47 / 98 / 94%, 69 / 95 / 95%, 92 / 100 / 98%.

No delay, a longer time between re-plans (no history, fixed / explicit / residual):

| Between re-plans, s | Nominal (fixed) | Gravity 7, friction 0.3 | Gravity 12, friction 1.0 |
|---|---|---|---|
| 0.1 | 100 | 58 / 98 / 94 | 75 / 91 / 86 |
| 0.2 | 97 | 94 / 95 / 97 | 36 / 45 / 42 |
| 0.3 | 64 | 91 / 95 / 92 | |
| 0.5 | 28 | 19 / 20 / 6 | |

- **Up to 0.1 s per plan little is lost; from 0.3 s the jump fails.** Gravity 12 is the first to go: at 0.14 s it has lost 20 to 35 points, where the other two cases have lost nothing; at 0.2 s the nominal case is at 72%. A re-plan takes 0.73 s, so the planner would have to be about 7 times faster to run as evaluated.
- **Most of the loss is from re-planning less often, not from the plan being late:** with no delay and 0.5 s between re-plans the nominal case is at 28%. MPPI makes one update per re-plan, and the run-up lasts about 2 s, so a slow planner has few updates before the jump.
- **Foreseeing the delay helps where it could be told apart:** nominal at 0.2 s, 72% against 52% (20 ± 8).
- **With a slow planner the RMA policy keeps more:** at 0.5 s per plan 25 to 30% against 2 to 5% without history.
- **The fixed planner's loss at gravity 7 and friction 0.3 depends on how often it re-plans.** Re-planning every 0.2 s it is at 94% (58% every 0.1 s), and the adaptive planners gain nothing there. This is not a better setting: at gravity 12 the same change takes every planner from 75 to 91% down to 36 to 45%. With fewer updates the plan stays nearer the one it starts from (run at 1.5 m/s, take off at 1.2 m/s), a gentler jump, which suits low gravity and falls short at high gravity. Over the two cells: fixed 66% every 0.1 s and 65% every 0.2 s; explicit estimates every 0.1 s, 95%. So the adaptive planners' gain is not from the re-plan period, but the size of the fixed planner's loss in one cell is.
- **Every foot on the box moves with the re-plan period too** (fixed planner, every 0.1 s and every 0.2 s): nominal 45% and 78%; gravity 7, friction 0.3, 23% and 86%; gravity 12, 64% and 33%.

**The other two questions.**

- **Seen and unseen.** Inside the policies' training ranges: gravity 7 to 12, trunk mass, friction down to 0.35 (the evaluations' 0.3 is just under). Outside: a constant pull (for the policies not trained with one), and the tilted landing box (6.22), which neither policy saw. The proposal's damages (motor faults) are still future work; the report now says so where it sets up the experiments.
- **Why the Go1.** mjlab ships the Go1 with its actuator parameters and no Go2. Nothing in the method is specific to the robot; a Go2 would mean both policies trained again and every sweep run again, with no real robot to gain it for.

**Open.** A planner that fits 0.1 s: a shorter rollout (1 s takes 0.36 s but did not land in one try), a coarser physics step in the copies, or several MPPI updates per re-plan on a faster rollout. Not started.

### 6.25 Tilted boxes in a row as the main result

**Status:** `measured` · 2026-12-06

**Decision (cpw, 2026-12-06).** The main result and the demo are jumps in a row over tilted boxes. The planner with the learned residual is the method; the one with explicit estimates is a comparison that is told the kind of change, not a main result. The claim: a policy, also one that adapts (RMA), fails on a change its training left out, and with the planner adapting online the same policy succeeds.

**Course and setting.** Three 2.5 m boxes rolled 20, -20 and 20 degrees, gap 0.5 m, no pause between jumps, the planner set to land deeper (6.23): `--pad-length 2.5 --pad-roll 20 --next-pad 0.5 2.5 0.0 -20 --next-pad 0.5 2.5 0.5 20 --landing-length 1.0 --pause 0 --start-vz 2.0 --goal-margin 0.4 --w-terminal 20`. Friction stays 1.0: on a slope with low friction the residual planner does not help (6.22), and at 20 degrees a foot needs 0.36. Neither the policies nor the residual's features were trained on a tilted box or on a pull.

**Screen** (32 runs per cell, all three boxes landed on, %; neither = policy without history with the fixed planner, policy only = RMA with the fixed planner, planner only = without history with the residual planner, both = RMA with the residual planner; `logs/mppi/tilt_seq/`):

| Condition | Neither | Policy only | Planner only | Both |
|---|---|---|---|---|
| Nominal | 81 | 91 | 78 | 88 |
| 10 N sideways (not in training) | 16 | 19 | 69 | 94 |
| Gravity 7 | 78 | 66 | 91 | 81 |
| Gravity 12 | 41 | 72 | 44 | 84 |

- **With the pull, both is far ahead:** 94% against 69% for the planner alone (25 ± 9 points on 32 runs) and under 20% for the other two. In a row the step is larger than on one box (80% to 97% in 6.19).
- **At gravity 12 the policy's level does the work** (72% and 84% against 41% and 44%), and the planner adds 12 points to it.
- **At gravity 7 the planner alone is ahead** (91% against 81%; within 1.2 standard errors on 32 runs).
- **The worst condition of each:** neither 16%, policy only 19%, planner only 44%, both 81%.
- The RMA policy is not behind on this course at nominal physics (91% and 88% against 81% and 78%), as it was on one tilted box (6.22).

**Main table** (all three boxes landed on, % ± one standard error; fixed and residual 96 runs with the screen's, explicit and true 64; `logs/mppi/tilt_seq/` and `main/` under it):

| Condition | Policy | Fixed | Explicit | Residual | True |
|---|---|---|---|---|---|
| 10 N sideways | No history | 14 ± 3 | 14 ± 4 | 76 ± 4 | 69 ± 6 |
| 10 N sideways | RMA | 34 ± 5 | 34 ± 6 | 91 ± 3 | 86 ± 4 |
| Gravity 12 | No history | 40 ± 5 | 31 ± 6 | 46 ± 5 | 38 ± 6 |
| Gravity 12 | RMA | 75 ± 4 | 86 ± 4 | 82 ± 4 | 88 ± 4 |
| Gravity 7 | No history | 66 ± 5 | 72 ± 6 | 90 ± 3 | 78 ± 5 |
| Gravity 7 | RMA | 64 ± 5 | 78 ± 5 | 84 ± 4 | 84 ± 5 |
| Nominal | No history | 86 ± 3 | 81 ± 5 | 79 ± 4 | 81 ± 5 |
| Nominal | RMA | 89 ± 3 | 84 ± 5 | 78 ± 4 | 91 ± 4 |
| Gravity 12 and 10 N sideways (64 runs every cell) | No history | 8 ± 3 | 5 ± 3 | 42 ± 6 | 39 ± 6 |
| Gravity 12 and 10 N sideways | RMA | 38 ± 6 | 47 ± 6 | 72 ± 6 | 73 ± 6 |
| Gravity 7 and 10 N sideways (64) | No history | 2 ± 2 | 3 ± 2 | 75 ± 5 | 77 ± 5 |
| Gravity 7 and 10 N sideways | RMA | 5 ± 3 | 8 ± 3 | 80 ± 5 | 81 ± 5 |
| 5 N sideways (64) | No history | 59 ± 6 | 48 ± 6 | 78 ± 5 | 81 ± 5 |
| 5 N sideways | RMA | 72 ± 6 | 83 ± 5 | 84 ± 5 | 88 ± 4 |
| 15 N sideways (64) | No history | 0 | 0 | 59 ± 6 | 69 ± 6 |
| 15 N sideways | RMA | 0 | 0 | 78 ± 5 | 72 ± 6 |

As neither / policy only / planner only / both, with the residual planner: pull 14 / 34 / 76 / 91, gravity 12 40 / 75 / 46 / 82, gravity 7 66 / 64 / 90 / 84, nominal 86 / 89 / 79 / 78, gravity 12 with the pull 8 / 38 / 42 / 72, gravity 7 with the pull 2 / 5 / 75 / 80, 5 N 59 / 72 / 78 / 84, 15 N 0 / 0 / 59 / 78. The worst condition of each over the eight: 0, 0, 42, 72.

- **Over the size of the pull** (0, 5, 10, 15 N): neither 86 / 59 / 14 / 0, policy only 89 / 72 / 34 / 0, planner only 79 / 78 / 76 / 59, both 78 / 84 / 91 / 78. With a fixed planner nothing is left at 15 N; both stays level, and its step over the planner alone grows (6, 15, 19 points at 5, 10, 15 N).
- **Gravity 7 with the pull needs the planner only** (75%, 80% with both): at low gravity the policy without history jumps well enough.

- **Gravity 12 with the pull is the condition that needs both** (2026-12-07): each level alone is at about 40% and the two together at 72%, 30 ± 8 points over the better one and level with the planner told the true gravity and pull (73%). One part of the change is in the policy's training and one is not.

- **Each level alone has a condition it fails, and they are different ones.** The policy alone fails the pull (34%), which its training did not have. The planner alone fails gravity 12 (46%, and 38% told the true gravity): the policy without history cannot make the jump there whatever is planned. Both stays at 78% or more in the first four conditions.
- **With the pull, both is 15 ± 5 points over the planner alone** (25 on the screen's 32 runs) and 57 over the policy alone.
- **Both is not first in every cell.** At gravity 7 the planner alone is at 90% against 84% (6 ± 5). At nominal physics the residual planner costs about 10 points with either policy (89% to 78% with RMA, 11 ± 5): a correction fitted where nothing has changed.
- **The explicit estimates are a fair comparison and no more:** nothing for the pull, which they cannot express (the same as fixed to the point); level with the residual at gravity 12 with RMA (86% against 82%); behind it at gravity 7 without history (72% against 90%).
- The residual planner is level with the planner told the true values, or ahead of it (gravity 7 without history, 90% against 78%, 12 ± 6; not explained).
- Not run on this course: low friction (the residual planner does not help on a slope with low friction, 6.22), a mass change.
- Figure: `uv run python -m mppi.plot_tilt_seq logs/mppi/tilt_seq logs/mppi/tilt_seq/main --conditions nominal g7 g12 side10 g12side10 --sweep 0:nominal 5:side5 10:side10 15:side15 --out logs/mppi/tilt_seq_sweep.pdf` (the report's `tilt_seq.pdf` is the same with `--narrow --sweep-label "Sideways pull, N"`: one column wide since 2026-12-08, before that `--size 5.2 2.4` across both columns).

**Video,** four rows, one robot each, each re-recorded at the next seed until it showed the outcome usual for its cell (the first seed did for all four), the cell's rate in each label: `logs/mppi/seq_tilt/tilt_seq_side10_rows.mp4`. The bottom row (both) was recorded again with one more condition, see next.

**The residual planner sometimes predicts a slide off the box that does not happen** (cpw saw it in the first video's bottom row: the plan's predicted path ran off the low side of the box after the landing, and the robot stayed). The drawn path is the plan's rollout in the planner's copies, 2 s ahead, from the last re-plan before take-off; success is counted on the robot, not on it. Logged for 32 runs per policy with the pull (the prediction's last point more than 0.15 m under the box's height counts as off; residual planner):

| Box | RMA: predicted off | of those, the robot stayed | No history: predicted off | of those, stayed |
|---|---|---|---|---|
| 1 (pull downhill) | 6 of 32 | 6 | 0 of 32 | 0 |
| 2 (pull uphill) | 4 of 32 | 0 | 4 of 32 | 1 |
| 3 (pull downhill) | 5 of 27 | 3 | 3 of 26 | 1 |

So with the RMA policy's features, where the pull points down the slope, about one prediction in five slides off although the robot holds; with the features of the policy without history it is rare. On one tilted 1 m box under coach-like plans the same copies predict the outcome right (`mppi.check_jump_prediction --pad-roll 20 --pull 0 -10 0`: 100% of 396 predictions made within 0.3 s of take-off, both policies), so it shows with the deeper landings of this planner setting or with the planner's own plans; not separated. The video's bottom row is now a run whose three predictions stay on the boxes (the second seed tried), which is the usual case.

**Blender renders** (cpw, 2026-12-07: everything that shows the simulation is rendered in Blender, the demos included). `mppi/blender_scene.py` now draws the planner's goal on every landing box's own tilted top (`--landing-length 1.0 --goal-margin 0.4`), has a weak sun so that the boxes ahead of the spot show (`--sun 0.8`), and renders one still with the robot at several frames (`--ghosts`, the report's figure of the course, `notes/report2/scene_seq_blender.jpg`). Five runs were recorded again with `--export` (each at the next seed until it showed its cell's usual outcome; the two with the residual planner also had to have predictions that stay on the boxes) and rendered with `--eye -2.8 -3.2 2.1 --target 1.5 0.25 0.1`, 400 frames each, about 11 minutes a clip:

- `logs/mppi/blender/tilt_seq_side10_rows.mp4`: the four combinations under the 10 N pull, in rows, with their rates.
- `logs/mppi/blender/three_tilted_boxes.mp4`: the course at nominal physics, policy without history, fixed planner.

The recordings and frames are in the session's scratchpad only. The videos from MuJoCo's renderer in `logs/mppi/seq_tilt/` are superseded.


### 6.26 The night of 2026-12-08: more seeds, and screens next to the main result

**Status:** `measured` · 2026-12-08

cpw gave the night of 2026-12-07 to experiments. All of it runs on the main course of 6.25 with the same options; nothing here is in the report yet. The scripts that ran it wrap `mppi.sim_mppi` without changing it and are kept next to the results, in `logs/mppi/tilt_seq/night_2026-12-08/` (not in the repository).

**Two more seeds of the main table** (seeds 3 and 4, fixed and residual planner, all eight conditions; `logs/mppi/tilt_seq/main/`). The fixed and residual planners now have 160 runs per cell in the first four conditions and 128 in the others; the explicit and true-value planners keep their 64. These numbers replace 6.25's, and the report's (working tree, 2026-12-08):

| Condition | Runs (fixed, residual) | Policy | Fixed | Explicit | Residual | True |
|---|---|---|---|---|---|---|
| Nominal | 160 | No history | 82 ± 3 | 81 ± 5 | 81 ± 3 | 81 ± 5 |
| Nominal | 160 | RMA | 85 ± 3 | 84 ± 5 | 82 ± 3 | 91 ± 4 |
| Gravity 7 | 160 | No history | 55 ± 4 | 72 ± 6 | 89 ± 2 | 78 ± 5 |
| Gravity 7 | 160 | RMA | 65 ± 4 | 78 ± 5 | 83 ± 3 | 84 ± 5 |
| Gravity 12 | 160 | No history | 40 ± 4 | 31 ± 6 | 48 ± 4 | 38 ± 6 |
| Gravity 12 | 160 | RMA | 71 ± 4 | 86 ± 4 | 84 ± 3 | 88 ± 4 |
| 10 N sideways | 160 | No history | 10 ± 2 | 14 ± 4 | 78 ± 3 | 69 ± 6 |
| 10 N sideways | 160 | RMA | 31 ± 4 | 34 ± 6 | 90 ± 2 | 86 ± 4 |
| 5 N sideways | 128 | No history | 61 ± 4 | 48 ± 6 | 79 ± 4 | 81 ± 5 |
| 5 N sideways | 128 | RMA | 72 ± 4 | 83 ± 5 | 85 ± 3 | 88 ± 4 |
| 15 N sideways | 128 | No history | 0 | 0 | 56 ± 4 | 69 ± 6 |
| 15 N sideways | 128 | RMA | 0 | 0 | 75 ± 4 | 72 ± 6 |
| Gravity 7 and 10 N sideways | 128 | No history | 2 ± 1 | 3 ± 2 | 70 ± 4 | 77 ± 5 |
| Gravity 7 and 10 N sideways | 128 | RMA | 6 ± 2 | 8 ± 3 | 83 ± 3 | 81 ± 5 |
| Gravity 12 and 10 N sideways | 128 | No history | 9 ± 2 | 5 ± 3 | 41 ± 4 | 39 ± 6 |
| Gravity 12 and 10 N sideways | 128 | RMA | 44 ± 4 | 47 ± 6 | 77 ± 4 | 73 ± 6 |

As neither / policy only / planner only / both: nominal 82 / 85 / 81 / 82, gravity 7 55 / 65 / 89 / 83, gravity 12 40 / 71 / 48 / 84, 10 N 10 / 31 / 78 / 90, 5 N 61 / 72 / 79 / 85, 15 N 0 / 0 / 56 / 75, gravity 7 with the pull 2 / 6 / 70 / 83, gravity 12 with the pull 9 / 44 / 41 / 77. The worst condition of each over the eight: 0, 0, 41, 75.

- **The picture of 6.25 holds.** Each level alone fails a different condition (the policy alone the pull, 31% and 0% at 10 and 15 N; the planner alone gravity 12, 48%), gravity 12 with the pull needs both (44% and 41% alone, 77% together, 34 ± 6 points over the better one), and under the pull both is 12 ± 4 points over the planner alone.
- **The residual's cost at nominal physics is gone.** 6.25 had about 10 points on 96 runs (89% to 78% with RMA, 11 ± 5). On 160 runs it is 85% to 82% with RMA (-2 ± 4) and 82% to 81% without history (-1 ± 4): the earlier gap was noise. The report's sentence is changed to say so.
- **At gravity 7 the planner alone stays ahead of both:** 89% against 83%, 6 ± 4.
- **Gravity 7 with the pull:** both is now clearly over the planner alone, 83% against 70% (12 ± 5); 6.25 had 80% against 75%.
- **Are the seeds independent runs?** Yes, as far as the data show. A robot's index does not predict its outcome over the seeds (dispersion ratio 0.98 over all cells), and the rates of a cell's seeds spread as binomial draws would (chi-square 130 on 136 degrees of freedom over all cells). One cell is an exception: gravity 7, no history, fixed planner, 78, 44, 75, 31 and 47% in its five batches (chi-square 22 on 4, p = 0.0002), a standard error of 9 points between batches against the binomial 4. The 5 N cell of the same policy and planner is the next (72, 47, 47, 78%; p = 0.01). Not explained; the difference is in how many robots stop on the first box. The table's and the figure's error for that cell is too small, and the report says so.
- Figures regenerated: `logs/mppi/tilt_seq_sweep.pdf` and the report's `tilt_seq.pdf`.

**Videos** (Blender, as in 6.25; labels carry the pooled rates above, set by `restack.py` in the night's folder; unlabelled clips in `logs/mppi/blender/clips/`, recordings in `logs/mppi/blender/recordings/`):

- `logs/mppi/blender/none_vs_ours_side10.mp4`, `none_vs_ours_side15.mp4`, `none_vs_ours_g12side10.mp4`: two rows for the slides, no adaptation against both levels (cpw, 2026-12-07), under 10 N, 15 N, and gravity 12 with 10 N.
- `logs/mppi/blender/tilt_seq_g12side10_rows.mp4`: the four combinations at gravity 12 with the pull, the condition that needs both. `tilt_seq_side10_rows.mp4` has its labels updated.
- `logs/mppi/blender/none_vs_ours_side10_force.mp4`: the 10 N video again with the pull drawn (cpw, 2026-12-09): a red arrow on the robot, 0.45 m long, pointing the way the force acts, and "10 N pull" beside it, in both rows; same recordings, camera and labels. `mppi/blender_scene.py --pull-arrow 0.45 --pull-label` (the arrow is the one of the report's first figure; the label is drawn close to the camera so that no rollout crosses it). Rendered by `logs/mppi/blender/recordings/side10/render_force.sh`, unlabelled clips in `logs/mppi/blender/clips/side10_force/`. The first video is kept.
- `logs/mppi/blender/side10_none.mp4` and `side10_ours.mp4`: the two rows of `none_vs_ours_side10.mp4` as separate videos, 1280x720 each, with the same labels (cpw, 2026-12-10, for the slides); from `clips/side10/neither_nominal.mp4` and `both_residual.mp4`.
- `logs/mppi/training/rma_training_mujoco.mp4` and `rma_training_blender.mp4`: the RMA policy at four points of its training (cpw, 2026-12-10), in rows: `model_0`, `model_500`, `model_1000` and `model_9999` of `logs/rsl_rl/go1_box_jump_agile_rma/2026-12-02_16-13-49_rma_teacher`, the teacher (its encoder sees the true randomized values), mean actions. The runs that trained the report's policies recorded no video, so these are replays: one robot, seed 0, on one course of the training task (wide run-up, gap 0.5 m, landing box 1 m), with the scripted coach's commands and the training's randomization; a fallen robot would stay where it fell instead of being reset. Iteration 0 stands still for the 6 s (in training, where actions are sampled, its episodes last 0.4 s on average); 500 runs and stops 1 m before the gap; 750 (not in the video) stops 0.25 m before the edge; 1,000 and 10,000 jump and land. The labels' rates are `Metrics/jump/on_pad` of the training log at that iteration, over the curriculum's courses: 0%, 70%, 91%. `logs/mppi/training/record.py` writes a MuJoCo clip and a recording for `mppi/blender_scene.py` per checkpoint; `render_blender.sh` renders and stacks them.
- `logs/mppi/training/rma_training_parallel_mujoco.mp4`: the training environment with its 4,096 robots at once (cpw, 2026-12-10, who wanted to see the parallel simulation, not the stages), 1920x1080, 10 s, MuJoCo's renderer. `logs/mppi/training/parallel.py sim` runs the teacher task as trained (4,096 robots, the curriculum's ten courses, randomization, noise, terminations and resets) with `model_9999`'s mean actions, robots spread over the levels and over their episodes as late in training, 6 s unrecorded and then 10 s saved. `parallel.py render` draws every robot on its own copy of the course it is on, 128 courses side by side and 32 rows of them (10 m by 3 m apart), and pulls the camera back from one robot (3.5 m) to the whole field (400 m). In the simulation, as in training, the robots share the ten courses and pass through one another; only the drawing spreads them out. Rendering takes 3 min.
- `logs/mppi/training/rma_training_parallel_blender.mp4`: the same 10 s of the 4,096 robots and the same camera path rendered in Blender (cpw, 2026-12-10), with the look of the other Blender videos: white robots, dark run-up boxes, the landing boxes orange so that the courses can be told apart from far away. `parallel.py export --out DIR` writes every mesh's pose at every frame, the boxes and the camera (0.9 GB); `logs/mppi/training/parallel_blender.py` draws them, one object per mesh (61,440 objects that share the robot's meshes and two boxes), moved with `foreach_set`, about 4 s per frame at 64 samples; the picture is made one stop brighter as the camera pulls back, because the boxes are dark. `render_parallel_blender.sh` renders in three processes and adds the label.
- `logs/mppi/training/rma_training_parallel_cmd_mujoco.mp4` and `rma_training_parallel_cmd_blender.mp4`: the same with every robot's velocity command drawn (cpw, 2026-12-10), a green arrow that starts 0.22 m above the trunk, 0.25 m long per m/s. The command is (vx, vy, wz, vz): the arrow is the planar part turned by the robot's heading, plus the take-off speed upward, which is zero until the jump is triggered, so the arrow tips up at take-off; the turn rate is not drawn, and a robot that has landed is commanded to stop and has no arrow. The commands were not saved in the first run and the simulation does not repeat, so this is a second run of the same kind (`parallel.py sim --name parallel_cmd`, then `render` and `export` with `--name parallel_cmd --commands`; `render_parallel_cmd_blender.sh`). These two also have a new camera path (cpw: move forward first, past many courses, then up, and stay on one robot for at least 3 s): 3 s on one robot from 3.5 m, chosen as one that runs up, jumps and lands in that time, then 120 m straight on at a height of 4.5 m in 5.5 s, passing over that robot, then up and back to the same view of the whole field; 12.4 s in all. `parallel.py` now draws this path only; the two videos without arrows have the earlier one, which went straight from the robot to the whole field.
- `logs/mppi/training/curriculum_levels.png`: the ten courses of the training curriculum in one picture (cpw, 2026-12-10), one strip per level, side views to scale rendered in Blender: the end of the run-up box with a robot on it, the gap (0.10 to 0.70 m) and the landing box (2.00 to 1.00 m). `logs/mppi/training/curriculum_data.py` takes the boxes and one robot's pose from the 4,096-robot run, `curriculum_blender.py` renders the strips, and ffmpeg labels and stacks them.

**Weak motors (screen).** cpw asked whether a motor fault is worth trying on this course. A motor's torque limit is scaled from the start of the run, at nominal physics, on the robots only: the rear right knee's (35.55 N·m) to 50%, 25% and 0%, and all twelve motors' to 70%. The fixed and the residual planner are not told, the residual's nominal twin stays healthy, and the planner told the true values has the weak motors in its copies. 32 runs per cell, one seed (`logs/mppi/tilt_seq/motor/`). Both policies were trained with every motor's torque limit at ×0.8 to ×1.1, and the RMA latent has it among its inputs; the residual's features saw no motor change.

| Torque limit | Policy | Fixed | Residual | True |
|---|---|---|---|---|
| Rear right knee at 50% | No history | 72 ± 8 | 72 ± 8 | 84 ± 6 |
| Rear right knee at 50% | RMA | 84 ± 6 | 88 ± 6 | 97 ± 3 |
| Rear right knee at 25% | No history | 53 ± 9 | 44 ± 9 | 69 ± 8 |
| Rear right knee at 25% | RMA | 75 ± 8 | 59 ± 9 | 84 ± 6 |
| Rear right knee at 0% | No history | 0 | 0 | 0 |
| Rear right knee at 0% | RMA | 0 | 0 | 12 ± 6 |
| All twelve at 70% | No history | 56 ± 9 | 41 ± 9 | 47 ± 9 |
| All twelve at 70% | RMA | 78 ± 7 | 72 ± 8 | 91 ± 5 |

As neither / policy only / planner only / both: 72 / 84 / 72 / 88 with the knee at 50%, 53 / 75 / 44 / 59 at 25%, nothing at 0%, 56 / 78 / 41 / 72 with all motors at 70%. Healthy, from the table above: 82 / 85 / 81 / 82.

- **Half of one knee's torque costs little,** although nearly every thigh and knee motor is at its torque limit at some point of every run (peak torque over limit 1.00 in every cell, the weak knee at its lowered limit). The failures are on the third box: the first two are landed on by 94 to 100%.
- **The residual planner does not help, and tends to cost.** Over the knee at 50% and 25% and all motors at 70%, both policies (192 runs): 62% against 70% with the fixed planner (-7 ± 5). Its features were never trained on a motor change.
- **The planner told the true limits does help:** 79%, 9 ± 4 points over the fixed one (13 ± 5 for the knee alone; with all motors weak only with the RMA policy, 91% against 78%). So the planner's level has room on a motor fault, and what is missing is in the learned features, not in the planner.
- **The policy's level helps:** with the fixed planner 79% with RMA against 60% without history (19 ± 7), also outside the ×0.8 its latent was trained on.
- **With a dead knee the residual planner does harm.** Fewer robots land on even the first box than with the fixed planner: 0% against 100% without history, 12% against 78% with RMA. A correction fitted far outside what the features were trained on misleads the planner.
- One seed, and the fault is there from the start. Motor faults stay future work; the next step would be features trained with motor changes among their conditions.

**A pull that starts in the middle of the course (screen).** The report's dynamics are constant within a run. Here the 10 N sideways pull starts when the robot begins the run-up on the first box it has landed on, so the first jump is undisturbed and the other two are pulled. No planner is told. 32 runs per cell, one seed, nominal physics (`logs/mppi/tilt_seq/midpull/`). The residual's fit accumulates over the run (forgetting 1.0, the main table's setting) or forgets with a factor of 0.96 per step, a memory of about 0.5 s (`--residual-forgetting 0.96`, the value of 6.21, not tuned here).

| Pull | Planner | No history | RMA | Both policies |
|---|---|---|---|---|
| From the first box on | Fixed | 22 ± 7 | 78 ± 7 | 50 ± 6 |
| From the first box on | Residual, no forgetting | 38 ± 9 | 72 ± 8 | 55 ± 6 |
| From the first box on | Residual, forgetting 0.96 | 53 ± 9 | 84 ± 6 | 69 ± 6 |
| Constant | Residual, forgetting 0.96 | 69 ± 8 | 75 ± 8 | 72 ± 6 |
| Constant (main table) | Residual, no forgetting | 78 ± 3 | 90 ± 2 | 84 ± 2 |
| Constant (main table) | Fixed | 10 ± 2 | 31 ± 4 | 21 ± 2 |

- **The residual follows a change in mid-course only if its fit forgets.** Over both policies: 69% with forgetting against 50% fixed (19 ± 9 points) and 55% without forgetting (14 ± 9). Without forgetting the first run-up's data, which had no pull, hold the fit back.
- **Forgetting costs when the change is constant:** 72% against 84% (-12 ± 6). So neither setting is right for both cases; a factor that adapts to the fit's error would be the next step. Single seed for the cells with forgetting.
- **The RMA policy with the fixed planner takes the late pull far better than the constant one:** 78% against 31%. With the constant pull most runs are lost on the jump to the second box (54% land on it; 13% without history); when the pull starts after a clean first landing, 91% land on the second box. The policy without history does not (34%).

**Lower friction (screen).** The main table is at friction 1.0, and 6.22 found the residual of no help on a slope at low friction. Foot friction 0.8 and 0.6 on this course, nominal gravity, 32 runs per cell, one seed (`logs/mppi/tilt_seq/friction/`); a foot holds on 20 degrees down to 0.36. Friction down to 0.35 is in the policies' training and down to 0.3 in the features', on level ground.

| Friction | Neither | Policy only | Planner only | Both |
|---|---|---|---|---|
| 1.0 (table above) | 82 ± 3 | 85 ± 3 | 81 ± 3 | 82 ± 3 |
| 0.8 | 84 ± 6 | 91 ± 5 | 91 ± 5 | 88 ± 6 |
| 0.6 | 25 ± 8 | 66 ± 8 | 9 ± 5 | 75 ± 8 |

- **Friction 0.8 costs nothing.**
- **At 0.6 the policy's level carries the course:** 66% against 25% with the fixed planner (41 ± 11). The losses are on the third box; the second is still landed on by 84 to 94%.
- **The residual planner helps only on top of the RMA policy** (75% against 66%, 9 ± 11) and costs with the policy without history (9% against 25%, -16 ± 9), as in 6.22. Both is still at 75%, 50 ± 11 points over neither.

**What the night adds up to.** The main table holds on more runs, and the one cost it showed at nominal physics is gone. Outside it: a late pull is followed if the fit forgets, at a price when the change is constant; weak motors and friction 0.6 are handled by the policy's level, the residual planner adding nothing there (motors) or only with the RMA policy (friction), while a planner told the true motor limits does better. All the screens are one seed of 32 runs per cell.

**The report's first figure: one jump, without adaptation and with both levels** (cpw, 2026-12-08: a figure for the top of the first page's right column, two rows, no rates, the planned path shown wrong, the change in dynamics drawn, a close-up of one jump, rendered in Blender). `notes/report2/teaser_figure.tex` with `teaser_none.jpg` and `teaser_ours.jpg`.

- **Which jump.** Under the 10 N pull, 139 of the 160 runs without adaptation land on the first box and are lost on the way to the second (the trunk ends 0.4 m to the low side, on the floor); 16 succeed and 5 are lost on the third. So the figure shows the second jump, from the recordings of the videos (`logs/mppi/blender/recordings/side10/neither_nominal.npz` and `both_residual.npz`).
- **Which plan.** Each row draws one plan, the one made when the robot is 0.66 m onto the first box (frame 165 without adaptation, 210 with), and the path driven from there. Without adaptation that plan runs along the box and lands on the next; the robot is off the low edge 0.9 s later. From the next re-plan on (0.1 s later) the fixed planner's own rollouts predict the fall, since they start from the robot's state: by then it cannot be prevented. With both levels the plan of the same instant stays on the box and reaches the next one, 0.3 m short of where the robot lands 1.5 s later (the plan is revised eight more times before take-off).
- **How.** `mppi/blender_scene.py` has new options for the still: `--still-plan` (the plan that stood at a frame), `--still-from` (where the driven path starts), `--pull-arrow` (the run's pull on every robot, a flat arrow that lies level, so that its direction reads in perspective), `--still-radii`, `--goal-box` (the goal on one box only) and `--spot-side`. The commands are in the header of `teaser_figure.tex`; a row renders in 4 s.
- **Room for it.** The figure takes about two fifths of a column. To stay at four pages the course's figure and the results' figure are now one column wide (`mppi.plot_tilt_seq --narrow`), and the course's figure stands under the new one on the first page. About six lines are free at the end (80 pt of the last column); AI and Society and the relation to the class are still to be written.
- `notes/report2/pack.sh` packs the report's sources into `logs/report2_latex.zip`.
