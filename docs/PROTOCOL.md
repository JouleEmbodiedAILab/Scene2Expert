# Native evaluation and interface reference

[Installation](../libero_plus/INSTALL.md) · [Recorded versions](../libero_plus/results/runtime.json) · [Protocol JSON](../libero_plus/results/protocol.json) · [Scores](../libero_plus/results/SCORES.md)

## Evaluation unit

We evaluated each of the 10,030 public variants once. We froze the controller before this run. The native simulator initialized the task, rendered both cameras, applied perturbations, advanced the physics and determined success. No delayed rendering, cached stand-in frames, recreated noise process or branch search was used in the target rollout. All four suites share the controller package. The suite name is available to the controller. We used the official implementation of [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182).

| Suite | Registry | Variants | Policy steps | Settling steps |
| --- | --- | ---: | ---: | ---: |
| Spatial | libero_spatial | 2,402 | 220 | 10 |
| Object | libero_object | 2,518 | 280 | 10 |
| Goal | libero_goal | 2,591 | 300 | 10 |
| Long | libero_10 | 2,519 | 520 | 10 |

The [runner](../libero_plus/run.py) enumerates each suite using zero-based indices. The CLI and result files use one-based variant numbers. It shuffles with Python seed 4813711 before selecting requested suites and optional ID. The full evaluation used seed 0 for Python, NumPy, Torch and the environment, and index 0 in the provided initial-state array. Each environment uses hard reset and 128 × 128 cameras. Settling sends ten zero-motion, open-gripper actions. Every submitted action advances the environment exactly once.

The [first batch](../libero_plus/results/first_batch.json) contains 560 distinct variants, two per task family and perturbation category, with zero-based indices within each suite. We then evaluated the remaining 9,470 variants in the same output directory. The runner skipped completed entries. Both batches used the same frozen controller. The [example traces](../libero_plus/examples/index.csv) and the [Long 710 walkthrough](TRACE.md) come from the scored run.

## Execution and scoring

We used Linux x86-64, Python 3.10.12 and eight NVIDIA RTX PRO 5000 72 GB Blackwell cards for EGL rendering. CPU workers ran the controller. We used five workers per device for the first batch and eight for the remaining variants. Workers recycled after 65 episodes. The evaluation sent 2,050,708 actions including 100,300 settling actions. To reproduce the two batches, run the commands below in order. To run all variants in a single pass, omit the first command and choose an empty output directory.

Run these commands from `libero_plus/` after following the [installation instructions](../libero_plus/INSTALL.md).

```bash
python run.py --libero-root "$PLUS_ROOT" --devices 0,1,2,3,4,5,6,7 --workers 5 --first-batch --output runs/full
python run.py --libero-root "$PLUS_ROOT" --devices 0,1,2,3,4,5,6,7 --workers 8 --output runs/full
python summarize.py runs/full --out runs/summary
```

Only the native done signal counts as success. Of the 262 unsuccessful episodes, 177 reached the end of the plan, 83 reached the step limit and two had no matching instruction. Construction may retry a RandomizationError up to twice before rollout. There were two construction retries and no execution exceptions. Resume skips each completed JSON record. Use a separate output directory for each configuration.

Pooled success is total successes divided by 10,030. The equal-category mean averages the seven unrounded ratios. All suite and perturbation tables are different partitions of the same attempts. The 48 [example traces](../libero_plus/examples/index.csv) illustrate episodes from the full run. The [family table](../libero_plus/results/families.csv) uses task metadata for post hoc analysis. Its mismatch column flags differences between evaluator grouping and dispatch. Such a difference alone cannot establish a language error.

## Controller interface

**No depth or privileged simulator state enters action selection.** The [runner](../libero_plus/run.py) owns the environment, initial state, external camera recording and score. The [observation adapter](../libero_plus/controller/s2e_observation.py) stores both RGB images for logging. The [policy call](../libero_plus/controller/scene2expert.py) passes the nine robot measurements and a callback for the wrist image. No callback provides depth, segmentation, object coordinates, contacts, rewards or evaluator metadata.

The controller keeps the suite, parsed instruction, past measurements, event history and calibration across steps. The simulator provides geometric and contact information to the training pipeline for supervision. At deployment, the policy uses fixed calibration and source-derived height estimates to project RGB keypoints into the world frame.

| Source | Input or output | Meaning and reuse |
| --- | --- | --- |
| Environment setup | suite string and task.language | Scene2Expert infers the task family once from these two fields. No category, public ID or initial-state vector is passed. |
| Native observation | robot0_eef_pos, robot0_eef_quat | Current world XYZ in metres and orientation XYZW, sampled every step |
| Native observation | robot0_gripper_qpos | Two finger positions in metres sampled every step. Their span estimates gripper gap. |
| Native observation | robot0_eye_in_hand_image | HWC uint8 RGB. Vision requests selected frames and retains channel positions and confidences. |
| Evaluator only | agentview_image, raw state, reward, done | Both cameras are rendered. The evaluator can record the front image for diagnostics. Only the wrist image influences control. Done stops evaluation. |
| Controller target | 11 floats | Desired world XYZ, XYZW, gripper and three control constants. Only the action goes to the simulator. |
| Controller action | 1 × 7 normalized floats | Three translation commands, three rotation commands, one gripper command. Positive closes and negative opens. Components are bounded by ±1. |
| Waiting | Repeated control | Holding and stabilization keep sending valid actions. There is no separate wait token. |
| Stop | None | No further action. JSON stores the evaluator’s stop reason and any additional detail from the controller. |
| Error | status=error and error text | Invalid, non-finite or out-of-range actions are rejected. An exception is logged and the environment is closed. |

The controller operates in software without an operator, network endpoint, physical robot, live calibration service, demonstration database or inference agent. Human work consists of specifying the research constraints, selecting development priorities and interpreting outcomes. Static policies and selection logic are supplied in the repository.

## File formats

- `results/episodes.csv` contains one line per variant with success, route, skill, stopping condition, steps, camera reads and recovery counts. A blank route denotes an absent selection. The parser and the simulation catalog can enumerate the same families in different orders. Both are zero-based.
- `runs/full/<Suite>/<ID>.json` records native outcomes, stage transitions, visual estimates and routing decisions. The seeded variant order and camera configuration are independent of the result. Runtime, progress and worker logs are under the run directory.
- A new native run produces `<ID>.npz` alongside each JSON. For N actions the fields are proprio[N+1,9], goal[N,11], chunks[N,1,7], action[N,7], stage[N], feedback[N,2] and reads[N+1,2]. The next proprio row follows the corresponding action. Feedback stores reward and done. The `reads` array flags policy access to the front and wrist images, in that order. Each stage label identifies the active motion primitive.
- Policy time t begins at 0 after settling. NPZ row j = t + 10. frame_t stores integer times for sparse image records, including diagnostic frames even if the policy never requested them. The native `rgb` array has shape K × 2 × 128 × 128 × 3, front then wrist. The `initial` array stores the supplied simulator state. Bundled examples omit raw initial states and images. Rerun with upstream assets to produce both locally.
- There are no physical joint-controller acknowledgments. The simulation action response and measured end-effector and finger feedback are the available signals. No hidden joint trajectory is supplied as a policy input.

For the score table and examples, no cloud-specific launcher or remote credentials are required. The metadata revision identifies the recorded checkout. The launcher uses the external checkout provided by the operator.
