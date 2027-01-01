# **1.83M total parameters, fewer than 0.30M active parameters per episode, 97.39% success on LIBERO-Plus.**

[![Scene2Expert by JouleLeap. The orange curve shows the end-effector height over 448 actions in Long 710. Open the grasp recovery walkthrough.](docs/scene2expert.png)](docs/TRACE.md)

<p align="center">
  <a href="docs/Scene2Expert.pdf"><strong>Technical report</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/INSTALL.md"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/controller"><strong>Code &amp; weights</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/training/README.md"><strong>Training</strong></a> &nbsp;·&nbsp;
  <a href="libero_plus/results/episodes.csv"><strong>All 10,030 results</strong></a>
</p>

### **Zero human demonstrations used in training.**

**Agent-free execution.** The controller uses no depth maps, object positions, or contact signals from the simulator.

The robot acts on **wrist RGB and proprioception**. It receives the suite and instruction once, then uses the end-effector pose and finger positions at every step. It requests a wrist image when it needs to locate an object or try again.

GPT-6.3 Astra wrote and ran simulation programs that generated all neural training data from the original LIBERO scenes.

- **1,826,976 neural parameters** across **7 visual CNNs and 6 MLPs**.
- **8.48 MB** for the complete controller, including Python code, weights and configuration.
- **9,768 successes in 10,030 native episodes**, one attempt per public variant.

We rebuilt all 13 networks from newly generated simulations in an isolated workspace. The [training recipe](libero_plus/training/README.md) includes the original LIBERO revision, data generators and all 60 training and assembly jobs.

## Scene2Expert — Compiling Embodied Intelligence into Tiny Neural Experts

**What would a robot need to carry on board if an agent could study its workplace in advance?**

Scene2Expert uses an offline agent as an **embodied intelligence compiler**. Give it a calibrated scene and a task description. It generates variations of the scene, tries alternative actions, trains small neural experts and writes the control programs that connect them. The output is a controller that runs locally, with **zero agent calls during execution**.

![Scene2Expert compiles simulated observations and action trials into neural experts and control programs. During execution, wrist images and robot feedback guide motion and recovery.](docs/pipeline.svg)

### From one representative scene to many possible situations

1. **Real to sim.** Start with a representative workcell. Measure the robot, camera, objects and contact geometry in enough detail to reconstruct the task in simulation.
2. **Sim to more sim.** Change the layout, surfaces, lighting and physical conditions. At a difficult moment, try several actions from the same simulated state. Use the outcomes to teach small experts where to look, how to move and when to retry.
3. **Sim to real.** Deploy the experts with a feedback controller. Each expert answers a narrow question, such as where the rim of a bowl is or whether the gripper closed on empty space.

### What we tested on LIBERO-Plus

Original LIBERO provides the calibrated workcells. We generated **437,400 training images** and compared candidate motions in simulation. We then ran the frozen controller on the perturbed LIBERO-Plus scenes. This tests **simulation-to-simulation transfer** across variations of 40 known task families. Reconstructing a physical workcell and transferring to hardware are separate steps in the research plan.

### How it acts without depth

The CNN finds an object in a **single 128 × 128 wrist RGB image**. Camera calibration and the measured wrist pose turn the detected pixel into a ray. The controller intersects that ray with a horizontal plane at the keypoint’s median height in the training scenes to locate the object horizontally. It can request another view if confidence is low.

The policy receives **no depth image, segmentation mask, ground-truth object pose, contact flag or reward**. The source simulator supplies labels during training. At evaluation time, the runner initializes and scores each episode separately from action selection. [Observation fields](docs/PROTOCOL.md#controller-interface) · [Projection code](libero_plus/controller/s2e_wrist_projection.py)

In [Long 710](docs/TRACE.md), the robot picked up the butter but missed the cream cheese. Its fingers closed to a gap of **1.08 mm**. The controller took another wrist image and selected a tilted grasp. The gap widened to **41.99 mm**, and the robot delivered the second item to the basket.

### Native evaluation results

| Spatial | Object | Goal | Long | All variants |
| ---: | ---: | ---: | ---: | ---: |
| 2,373 / 2,402 | 2,482 / 2,518 | 2,451 / 2,591 | 2,462 / 2,519 | **9,768 / 10,030** |
| 98.79% | 98.57% | 94.60% | 97.74% | **97.39%** |

Each variant contributes one episode to the headline result. Giving the seven perturbation categories equal weight yields **97.50%**. Object layout changes account for 170 of the 262 failures. The controller uses wrist images, so the camera-viewpoint score tells us little about recognition from a perturbed external camera.

[Seven perturbations](libero_plus/results/SCORES.md) · [Breakdown by suite and perturbation](libero_plus/results/suite_category.csv) · [Task families](libero_plus/results/families.csv) · [Numerical traces](libero_plus/examples/index.csv)

### How to interpret the result

We describe Scene2Expert as a **suite-conditioned hybrid controller built by an offline agent**. The agent writes task programs and geometric control rules as well as training neural experts. During execution, the supplied suite and instruction select a program. One visual CNN, a subset of the MLPs and a feedback controller operate the arm. There is no runtime VLM, VLA, world-action model, code generation or simulator search.

**Language and development history.** A rule-based parser maps instructions to known tasks. It handles simulator suffixes and includes aliases informed by public LIBERO-Plus paraphrases. Open-ended language understanding is outside the scope of the small networks. A 560-episode public pilot informed work on texture augmentation and recovery. The full run includes those variants. The reported score describes the entire system, including its rules and this development history.

[Method and parameter counts](docs/METHOD.md) · [Evaluation protocol](docs/PROTOCOL.md) · [Proposed benchmark entry](libero_plus/SUBMISSION.md)

### Reproduce the score table

Start in the repository root. Python's standard library is sufficient to summarize the recorded episodes.

```bash
cd libero_plus
python summarize.py results/episodes.csv --out report
```

To collect new rollouts, follow the [installation instructions](libero_plus/INSTALL.md) and run the following commands from [libero_plus/](libero_plus). The first command runs the example above. The next two evaluate all four suites and summarize the results. Reuse the same output directory to resume an interrupted run.

```bash
python run.py --libero-root "$PLUS_ROOT" --suite Long --id 710 --output runs/one
python run.py --libero-root "$PLUS_ROOT" --devices 0 --workers 1 --output runs/native
python summarize.py runs/native --out runs/report
```

[Controller entry point](libero_plus/controller/scene2expert.py) · [Training source](libero_plus/training/src) · [Third-party materials](libero_plus/THIRD_PARTY.md) · [MIT License](LICENSE)

The deployment size covers the 30 uncompressed files in [controller](libero_plus/controller). Dependencies, simulator assets, training code and result files are separate. Active parameters count distinct neural coefficients used at least once in an episode. The figures above are self-reported.

---

<sub><strong>A Note from the Submitter</strong></sub>

<sub>I'm a little sorry for using a sensational headline to attract attention.</sub>

<sub>It is now an indisputable fact that agents powered by large models possess extraordinarily powerful capabilities for understanding embodied tasks, far beyond what people once imagined possible. However, how to actually make use of these capabilities of large models in real, practical, real-world tasks directly related to production remains an important, interesting, and highly promising open question. Scene2Expert is our preliminary exploration of this question, and we hope it will inspire further exploration by our colleagues.</sub>

<sub>We will soon share the performance of the Scene2Expert framework on real-robot tasks.</sub>

<sub>Kangyun Zhou</sub><br>
<sub>JouleLeap 焦耳阶跃</sub>&nbsp;&nbsp;<a href="https://github.com/JouleLeap"><img src="docs/jouleleap.svg" width="130" align="middle" alt="JouleLeap on GitHub"></a>
