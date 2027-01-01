# Scene2Expert — Compiling Embodied Intelligence into Tiny Neural Experts

[Overview](../README.md) · [Technical report](Scene2Expert.pdf) · [Training pipeline](../libero_plus/training/README.md) · [Protocol](PROTOCOL.md) · [Example](TRACE.md)

## An embodied intelligence compiler

What can we decide about a robot's job before the robot starts moving? In a calibrated workcell, we can measure the camera geometry once, simulate many ways a grasp could fail and identify motions worth trying. The controller still needs live observations to locate a moving object and decide whether a grasp actually worked.

Scene2Expert assigns the offline work to an agent. We call this role an **embodied intelligence compiler**. It takes a scene model and task specification as input. It produces a runnable controller made of neural experts, calibrated constants and explicit control programs. The agent participates in system design, simulation and training. The resulting controller runs without an agent.

![Compilation and closed-loop execution](pipeline.svg)

| Step | Information available | What the agent or controller does |
| --- | --- | --- |
| Model the task | Geometry, robot kinematics, cameras, assets and contact constraints | Define observable keypoints, candidate contacts and the order of operations. |
| Expand the scene | A simulator that can vary initial conditions and branch from a shared state | Generate labeled images and compare successful and failed continuations after the same approach. |
| Compile the controller | Observations, contact events and branch outcomes | Train visual and decision experts. Combine them with geometric control and recovery rules. |
| Execute | Instruction, suite, wrist images, end-effector pose and finger positions | Locate objects, select motions, track targets and retry when feedback indicates a miss. |

Consider the rim of a bowl. Its approximate height can come from the source model. Its current horizontal position must be estimated from the wrist image. The controller projects the detected keypoint onto the calibrated plane, then evaluates contact choices. The gripper gap and tracking history tell it whether to continue. This division determines which quantities the simulator must vary and which labels it must provide.

The broader real-to-sim-to-real proposal starts from one representative physical workcell. In this experiment, original LIBERO supplies multiple calibrated source workcells and LIBERO-Plus supplies the perturbed target scenes. The result measures simulation-to-simulation transfer within 40 known task families. It leaves physical scene reconstruction, hardware transfer and unseen task semantics for separate experiments.

## Development boundary

- **Offline agent.** GPT-6.3 Astra wrote the generation programs, curriculum, geometric skills, ranking and recovery code. Original LIBERO and procedural randomization produced all neural fitting samples. Training used zero human demonstrations. Source simulation exposes object poses, segmentation, contact and outcome labels for supervision.
- **Public target exposure.** Developers reviewed public LIBERO-Plus instructions and earlier results. The frozen parser inherits wording and suffix rules from that work. Results from a 560-case pilot motivated broader surface appearance training and better second-object recovery. Those cases are included in the full run. This exposure informed development before the final evaluation.
- **Deployment.** One frozen controller runs the four suites, with suite identity supplied externally. It receives the natural-language instruction, wrist RGB, end-effector pose and gripper positions. It has no simulator handle, object-state API, reward input, perturbation label, variant ID, agent service or online parameter updates. The evaluator uses native terminal feedback to stop and score. The controller does not synthesize programs at test time.
- **Interpretation.** This is a task-specialized system with agent-assisted offline development. The policy combines learned perception and scoring with substantial human-readable procedural structure. Reported success measures the entire system. It cannot be attributed solely to parameter count, to learned control, or to the offline agent.

## Parameter accounting

| Component | Input → hidden → output | Copies | Parameters per copy |
| --- | --- | ---: | ---: |
| Wrist keypoints | 128 × 128 RGB → 11 heatmaps of 64 × 64 | 7 | 254,131 |
| Motion ranking | 56 → 96 → 64 → 128 | 1 | 20,000 |
| Hold | 81 → 48 → 24 → 1 | 1 | 5,137 |
| Release | 81 → 48 → 24 → 1 | 1 | 5,137 |
| Regrasp | 45 → 64 → 48 → 32 | 1 | 7,632 |
| Inclined regrasp | 45 → 48 → 32 → 64 | 1 | 5,888 |
| Insertion follow-up | 38 → 48 → 32 → 25 | 1 | 4,265 |

The full system has 1,778,917 CNN and 48,059 MLP coefficients, including biases and trainable normalization parameters. The count excludes buffers, calibrated constants, the 40 × 128 motion prior table, insertion priors and executable code. All of these are included in the deployment byte count where stored. Run `python tools/parameters.py` for the accounting.

One route fixes the visual expert for the episode. Counting each distinct parameter at most once, the maximum for one CNN plus the ranking, hold and release networks is **284,405**. The retry path can evaluate both recovery heads, including the standard regrasp head when the inclined head supersedes its choice, reaching **297,925**. The dedicated cup-insertion routine instead uses a programmed grip and the seating head, bounded by **288,670**. The insertion sequence does not run the multi-object retry routine. Repeated observations do not introduce another CNN. These bounds count coefficients. They exclude operation counts and process memory. A worker may cache more than one CNN across episodes.

The controller contains 21 Python modules, seven PyTorch checkpoints and two JSON files, totaling **8,475,560 bytes** before compression. A different checkout's newline conversion can change this number. The evaluation harness, training code, logs, interpreter, libraries and assets are excluded from this figure.

## From instruction to state

1. [The parser](../libero_plus/controller/s2e_instruction.py) converts the suite and instruction into a role program. It normalizes punctuation, removes simulator suffixes and uses lexical tests in a fixed order. Unmatched inputs have no valid policy. The [adapter](../libero_plus/controller/scene2expert.py) translates the parser's order to the source ordering.
2. [The schema](../libero_plus/controller/s2e_visual_groups.py) maps the route to one of seven visual groups. Object, Spatial and Goal each use one group. Long uses four, covering kitchen objects, food packages, cups and a study. The ranker encodes the inferred families as 0–39 in Object, Spatial, Goal and Long order. The public variant number is unavailable to the ranker.
3. [Task roles](../libero_plus/controller/s2e_task_roles.py) identify required channels and a calibrated survey pose. Spatial has relationship-specific channels such as the bowl between two references. This design encodes known relations in supervision. It does not implement generic scene-graph reasoning.
4. [Vision](../libero_plus/controller/s2e_wrist_projection.py) invokes a CNN at the survey pose. With a minimum channel score below 0.36, the controller may move to an alternate view, then retain the stronger estimate for each channel. A later physical failure can trigger another observation. Coordinates from earlier frames are reused between updates.

## Localization without depth

The only live sensory inputs to action selection are a 128 × 128 RGB image from the wrist when requested, the current end-effector position and orientation, and two finger positions. The supplied suite and instruction identify the task once. The controller estimates contact from tracking errors and gripper motion. It receives no depth map, ground-truth segmentation, object pose, contact flag or reward.

The distinction matters for localization. We already know the camera mounting geometry and store the median world height of each keypoint channel from source training images. A detected pixel and the calibrated camera pose determine a viewing ray. The stored height supplies the additional constraint needed to estimate horizontal position. A mismatch in height can shift that estimate. The controller can take another wrist image, but it has no live depth measurement.

See the [observation adapter](../libero_plus/controller/s2e_observation.py), [controller interface](../libero_plus/controller/scene2expert.py) and [projection implementation](../libero_plus/controller/s2e_wrist_projection.py).

### From an RGB image to a world position

[The CNN](../libero_plus/controller/s2e_keypoint_network.py) uses convolution, batch normalization and SiLU. Three resolution levels at 64, 32 and 16 pixels are fused by nearest-neighbor upsampling and concatenation with a coordinate grid. Sigmoid heatmaps are decoded using a squared-confidence centroid in a local neighborhood of the peak. A border penalty downweights near-edge predictions.

For the current end-effector pose (p, R), the camera origin is **c = p + R [0.05, 0, −0.097]ᵀ** in metres. The 75° field of view and fixed camera axes turn a predicted pixel into a world-space ray d. Given the channel height h from source simulation, the position is **c + d (h − c_z) / d_z**. This makes camera calibration and the height prior explicit. Movable-object XY estimates come from image predictions. Fixed survey poses, fixture geometry and some absolute motion heights remain in the program.

The environment renders both cameras. The policy uses only wrist images, so its 100% success in the camera-viewpoint category does not establish robustness to external camera changes. Across the 10,030 episodes, the controller requested one wrist image in 9,013 episodes, two images in 1,012 episodes and three images in 3 episodes. The parser found no matching program in the remaining 2 episodes.

## Motion selection

[State features](../libero_plus/controller/s2e_motion_features.py) combine a 40-way inferred task code, up to four XY locations, pairwise offsets and radial distances. Unused location slots are zero-filled. For a task t and a candidate k, n counts attempted source branches, h counts successes and c is the mean successful duration in control steps. The initial prior is

```text
P(t,k) = (h + 0.5) / (n + 1) − 0.00009 × c
score  = 0.62 × P(t,k) + 0.38 × sigmoid(rank(state))[k]
```

A zero-success candidate has zero duration penalty. Candidates with n below max(2, 0.33 × the task's largest n) receive a negative prior and are masked. A [source validation rule](../libero_plus/training/src/s2e_select_priors.py) can lock a candidate if an earlier candidate set wins by at least two successes and used only one action on the task. It locked upper-drawer placement to candidate 23. This rule fixes the motion choice for that family. Of the 40 families, 32 admit 16 candidates, four admit 32, three admit 96, and one admits a single candidate.

The [selector](../libero_plus/controller/s2e_motion_selection.py) picks one whole motion program. The [candidate sets](../libero_plus/controller/s2e_combined_motions.py) specify contact offsets, poses, ordering, transit clearances and release parameters. In 9,799 of 10,028 routed episodes the first choice was the most common one for its routed family. In 6,184 it matched the prior alone. Identical candidate numbers can still mean different trajectories as measured targets and tracking errors vary. The networks score predesigned alternatives. They do not output the complete seven-dimensional control stream.

## What the programs supply

| Program | Explicit design decisions | Learned or measured quantities |
| --- | --- | --- |
| Object | Packaging grip family, basket transfer order, calibrated heights | Item and basket XY, candidate score, grasp feedback |
| Spatial | Relationship channel, bowl-rim parameterization and view | Rim direction selected by source trials, visual target and plate location |
| Goal | Drawer slide axis, contact geometry, offsets for plate, rack, switch and cabinet | Handle or object pose, selected motion, measured pull endpoint |
| Long | Role order, destination binding, matched pair offsets and door mechanics | Vision, ranking, grip quality and selected recovery |

Examples include [pushing a plate twice](../libero_plus/controller/s2e_edge_contacts.py) towards a point 210 mm from the stove reference, [placing two packages](../libero_plus/controller/s2e_transfer_geometry.py) at opposite basket offsets, [inserting a cup](../libero_plus/controller/s2e_contact_geometry.py) before closing a hinged door, and [pressing a lower drawer shut](../libero_plus/controller/s2e_manipulation.py) after placing a bowl. The dual-cup program assigns white and yellow-white cups to separate plate channels. Plans are written for these known tasks.

## Feedback and recovery

[The geometric servo](../libero_plus/controller/s2e_servo.py) measures position error in world metres and orientation error as a rotation vector in radians. It multiplies these by 31 and 3.5, clips translation by the stage cap and rotation at ±0.9, and appends the gripper command. Typical completion thresholds are 7 mm and 0.087 rad after two steps. A stage can also end on its configured timeout. Holding continues to send control commands. Program completion never awards success.

The hold and release MLPs use the task, role and proprioceptive events from descent, grip, lift, carry and lower. Source lift labels require more than 38 mm of vertical motion. Release supervision uses episode outcome with role filtering and can reflect later failures.

- For eligible grasps, a hold score below 0.27, finger gap under 4 mm and at least 105 steps left can trigger a retry. The single-transfer branch can switch to the next ranked candidate.
- [Multi-stage recovery](../libero_plus/controller/s2e_regrasp_policy.py) revisits the survey pose and updates only the failed target when the detection is finite, confidence exceeds 0.19 and horizontal displacement is below 165 mm. The regrasp network scores 32 candidates. When the gripper stops more than 20 mm above a package, the [inclined-grasp network](../libero_plus/controller/s2e_inclined_grasps.py) selects from 64 alternatives. A second empty grasp can stop the plan.
- A release score below 0.55 with stored finger gap above 3 mm, XY tracking error above 27 mm and at least 24 steps left can trigger a lift, realignment and renewed descent.
- After cup insertion and retraction, the [seating expert](../libero_plus/controller/s2e_policy.py) combines a 25-way score with a source success prior at weights 0.4 and 0.6. It adjusts transverse offset, height and tilt.

The full run triggered the multi-stage recovery routine in 160 episodes. Of these, 149 finished successfully, all in the same cheese-and-butter family. These counts describe the episodes that triggered recovery. Estimating how many retries changed the outcome requires a paired comparison. [A worked trace](TRACE.md) shows how the measurements affected one choice.
