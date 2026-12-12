# Questions after the final presentation: preparation

cpw takes the questions after slide 13 (2026-12-10). There are two minutes, so expect two to four questions. Every number below is from the second report or from `notes/ideas.md`, and was checked against the evaluations on disk on 2026-12-09.

## How to use the two minutes

- **Answer in the first sentence** (yes, no, or the number), give one number that supports it, and stop. About 20 seconds per answer.
- **Not tested?** Say so, then give the closest thing we have: "We have not tested that. The closest is ...".
- **Slides to go back to:** from the last slide, ← once is the limitations (slide 12), ← three times is the chart (slide 10).
- **If nobody asks,** offer answer 6 yourself: "One thing we did not have time for is where it breaks."

## The eight most likely questions

Each "Say" is written to be spoken and takes 20 to 25 seconds.

### 1. Is it real-time? Could it run on a real robot?

**Say:** "Not yet. One re-plan takes 0.73 seconds and the robot needs one every 0.1, so we are about seven times too slow. In simulation the robot waits for the planner. The time is set by the length of a rollout, 100 policy steps, not by the number of samples: 16 samples still take 0.63 seconds. So we need a shorter or cheaper rollout, not fewer samples."

**If pressed:**
- In an earlier test on one box, the jump still worked when the plan arrived 0.1 s late and the planner knew its own delay. At 0.14 s success fell by 20 to 35 points.
- The second gap for hardware is the state. The residual compares the robot with a twin simulator that restarts from the robot's full state at every step. In simulation we read that state exactly; on a robot a state estimator would supply it, and its error would enter the residual.
- No hardware tests are planned for this project.

### 2. Why two levels? Why not the planner alone, or a policy trained on more cases?

**Say:** "Because each one fails where the other works. The policy alone lands 0% under a 15 N pull, which its training did not have. The planner alone lands 48% at gravity 12: it can change the commands, but not how the policy jumps. Even a planner given the true gravity gets 38% there. And training on more cases only covers the cases you thought of in advance."

**If pressed:** with gravity 12 and the pull at once, each level alone is at 44% and 41%, and both together at 77%.

### 3. Is the pull really unseen? Training had pushes, and the residual has a constant term.

**Say:** "Training has short random kicks, up to 0.3 m/s every two seconds or so, but never a steady force. The policy alone shows that: 31% at 10 N and 0% at 15. The residual's features were trained with no pull at all. Three of its eleven columns are constant accelerations, as in Neural-Fly, so it can express a steady force. Whether there is one, in which direction and how strong, it fits during the run-up."

**If pressed (be straight about it):**
- We added the three constant columns after the eight learned ones failed on a pull. Features learned from gravity, friction and mass changes cannot express a horizontal force in flight.
- So "not told the kind of change" means: no pull is in any data, and nothing tells the planner that a pull is present. A steady force is still something the model can represent by design.
- What it cannot represent is an effect that is not linear in the coefficients, such as a friction limit (answer 6).

### 4. Why is it only about 80% when nothing has changed?

**Say:** "Because the course itself is outside training. The policy learned one jump onto a level box and then stops. Here it jumps three tilted boxes without stopping. Almost every run lands the first box; most failures are on the third, after a run-up of only 2.5 metres. So about 80% is what this course allows, and adaptation is measured against that."

**If pressed:** at nominal dynamics with neither level adapting, 2% of runs fail the second jump and 16% the third. With boxes of 2 m instead of 2.5 m, only 38% reach the third.

### 5. Are the differences significant?

**Say:** "The main ones are. Each bar has 128 to 160 runs, so one standard error is at most 4 points. Under the pull, both levels are 59 points above the policy alone. With gravity 12 and the pull, both are 34 points above the better single level, with a standard error of 6. What we do not claim: at gravity 7 the planner alone is 6 points above both, and that is within two standard errors."

**If pressed:**
- One cell varied between batches more than chance allows: gravity 7 with neither level adapting, 31% to 78% over five batches of 32 runs. We have no explanation. Every other cell spreads as independent runs would.
- Runs are not repeatable at a fixed seed (GPU simulation), so the numbers pool several seeds.
- The planner given the true physics has 64 runs per cell, so its standard error is up to 6 points.

### 6. Where does it break?

**Say:** "In three places. A bigger pull: at 15 N both levels still land 75%, the planner alone 56%, and everything else 0. Low friction on the tilted boxes: the residual does not help, because a friction limit is not linear in its coefficients. And weak motors: in a small test the residual did not help either. The RMA policy did, because motor strength is in its training."

**If pressed (small tests, 32 runs per cell, one seed, not in the report):**
- Friction 0.6: neither 25%, policy alone 66%, planner alone 9%, both 75%. Friction 0.8 costs nothing.
- Weak motors (one knee at 50% or 25%, or all motors at 70%): residual planner 62% against 70% fixed, a planner told the true limits 79%, RMA policy 79% against 60% without history. A dead knee fails every controller.

### 7. How fast does it adapt?

**Say:** "The policy's estimate uses the last half second. The planner refits its 11 coefficients at every step from the whole run-up so far. The first take-off comes about 2.5 seconds after the start, so that is all the data it has for the first jump. If the change starts in the middle of a run, the fit has to forget old data: in one test, 69% with forgetting against 55% without."

**If pressed:** we did not measure the shortest time the residual needs. Forgetting costs 12 points when the change is constant, so neither setting suits both cases.

### 8. What is new compared with RMA and Neural-Fly?

**Say:** "The parts are known: MPPI, RMA, and Neural-Fly's residual. What is new is having both in one controller and asking what each one covers. The residual sits inside a sampling planner whose rollouts contain the learned policy and contacts. It is measured against a twin simulator that restarts from the robot's state at every step, so it is exactly zero when nothing changed. And the experiment keeps apart changes inside training and changes outside it."

## Shorter answers

- **Why MPPI and not a gradient-based MPC?** The rollouts pass through a neural policy and contacts in a GPU simulator. Sampling needs no gradients and runs in parallel.
- **Why plan commands and not joint torques?** The plan stays at 17 numbers, and the policy handles the contacts at 50 Hz. DIAL-MPC samples at joint level, with 2,048 samples.
- **What is in the cost?** Geometry only: the trunk's distance from the goal over time and at the end, the time spent fallen, and the speed left at the end. No term knows about the change.
- **Does the residual hurt when nothing changed?** No measurable cost: 85% to 82% with the RMA policy, a difference of 2.5 ± 4 points. It costs 18% more compute.
- **Why is the planner with the true physics not at 100%, and sometimes below the residual?** It fixes the model, not the task: at nominal dynamics it is the same as the fixed planner. It has 64 runs per cell, so those gaps are within noise.
- **Explicit estimates against the residual?** Estimators of gravity and friction, which are told the kind of change. With the RMA policy at gravity 12 they are level with the residual (86% and 84%). Under the pull they do as fixed physics does (14% and 34%).
- **How big is 10 N?** The robot is 12.7 kg, so 10 N is 8% of its weight and accelerates it sideways at 0.8 m/s². Without adaptation: 61% at 5 N, 10% at 10 N, 0% at 15 N.
- **Do the rollouts include the policy's adaptation?** Yes. Each copy starts from the robot's full state, including the policy's history.
- **How long is training?** The policy: 10,000 PPO iterations with 4,096 robots, 1.5 h on one RTX 5080. RMA's second phase: 13 minutes. The residual's features: 6,144 recorded jumps, 20 seconds.
- **Why the Go1?** The framework ships its model. Nothing in the method is specific to it.
- **How does it relate to the class?** MPPI is path-integral stochastic optimal control used as MPC. PPO is a policy-gradient method. An unknown change in dynamics makes the problem a POMDP, which is why history helps. The residual fit is least-squares system identification.

## Numbers at hand

Runs that land on all three boxes, %.

| Condition | Neither | Policy only | Planner only | Both |
|---|---|---|---|---|
| Nominal | 82 | 85 | 81 | 82 |
| Gravity 7 | 55 | 65 | 89 | 83 |
| Gravity 12 | 40 | 71 | 48 | 84 |
| 5 N pull | 61 | 72 | 79 | 85 |
| 10 N pull | 10 | 31 | 78 | 90 |
| 15 N pull | 0 | 0 | 56 | 75 |
| Gravity 7 and 10 N | 2 | 6 | 70 | 83 |
| Gravity 12 and 10 N | 9 | 44 | 41 | 77 |

A planner given the true physics, with the RMA policy: 86% under the 10 N pull, 88% at gravity 12, 73% with gravity 12 and the pull. With the policy without history at gravity 12: 38%.

Planner: 256 samples, 2 s horizon (100 policy steps), a plan of 17 numbers, one re-plan every 0.1 s on the run-up, 0.73 s of compute per re-plan, temperature 3. Residual: 18 outputs, 11 coefficients (8 learned features, 3 constant), ridge regression. RMA: a latent of 8 numbers from the last 25 steps (0.5 s).

## Where the slides invite a question

- **Slide 2** motivates with a slippery floor, a heavier body and a weakened motor, and the results are gravity and a pull. Friction and motors were only screened (answer 6). Mass is randomized in training but is not a test condition on this course.
- **Slide 7** says the residual is "not told the kind of change" (answer 3).
- **Slide 12** names the 0.73 s per re-plan (answer 1) and the redundancy at gravity 7 (answer 5).
- **Slide 13** shows the repository, branch `dev`.
