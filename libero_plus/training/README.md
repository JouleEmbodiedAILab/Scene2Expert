# Training Scene2Expert in original LIBERO

We generated the training data in a fresh workspace and trained all seven visual CNNs and six MLPs without any existing checkpoints or human demonstrations. The exported controller is the one evaluated in all 10,030 episodes. The [60 jobs](plan.json) cover calibration, rendering, branch simulation, fitting and assembly. [Vision settings](vision.csv), the [input manifest](inputs.csv) and the [training record](record.md) describe the run.

The sample files occupied 29.65 GB. The package provides the generators and training code. It omits the generated archives, simulator assets and simulator source. Keep the training workspace separate from all benchmark results.

## 1. Prepare the source scenes

Use Linux x86-64 and Python 3.10. Start in the repository root and run the following commands in the same shell. The [source revision](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) comes from the original LIBERO archive used for this run. Use an empty directory on a local filesystem. Leave room for the checkout, the isolated source copy, the generated samples and intermediate files.

```bash
cd libero_plus
export BUILD_ROOT="$PWD/work"
mkdir -p "$BUILD_ROOT"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$BUILD_ROOT/checkout"
git -C "$BUILD_ROOT/checkout" checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python3.10 training/prepare_source.py "$BUILD_ROOT/checkout" "$BUILD_ROOT/scenes"
```

The [source preparation script](prepare_source.py) copies the original assets, environment code, utilities, benchmark definitions and exactly ten BDDL files for each of the four suites. The simulator generates fresh initial states. The copy excludes the initial-state banks, demonstrations and any other benchmark environment. Do not install LIBERO-Plus into the training environment.

## 2. Set up simulation and fitting

CPU simulation uses Mesa EGL with llvmpipe and the vendor file /usr/share/glvnd/egl_vendor.d/50_mesa.json. CUDA fitting uses PyTorch 2.8.0+cu128. The run used NumPy 1.26.4 in the simulator and 2.2.6 for fitting. The commands below use separate Python environments to give the two sets of dependencies the same precedence as the isolated run. Install the system libraries for your distribution and the appropriate NVIDIA driver. On a Debian-family system use the following commands.

```bash
sudo apt-get install git libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglvnd0 libexpat1 libfontconfig1-dev libmagickwand-dev
python3.10 -m venv .sim
.sim/bin/python -m pip install --upgrade pip setuptools wheel
.sim/bin/python -m pip install -r requirements.txt
.sim/bin/python -m pip install --no-deps -r requirements-overlay.txt
python3.10 -m venv .fit
.fit/bin/python -m pip install --upgrade pip setuptools wheel
.fit/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.fit/bin/python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python-headless==4.12.0.88
export FIT_PYTHON="$PWD/.fit/bin/python"
```

## 3. Run the full build

The [parallel launcher](parallel.py) follows the recorded job dependencies. It overlaps CPU rendering with fitting and assigns each fitting job one of the listed local CUDA devices. The reference allocation was 112 logical CPU cores, five concurrent CPU jobs and two NVIDIA RTX PRO 5000 72 GB GPUs. Individual collectors can fork up to 92 workers. Use a fresh working directory for the first invocation.

```bash
.sim/bin/python training/rebuild.py --plan
.sim/bin/python training/parallel.py --libero "$BUILD_ROOT/scenes" --work "$BUILD_ROOT/run" --gpu-python "$FIT_PYTHON" --devices 0,1 --cpu-jobs 5
```

On a smaller host, use --devices 0 and --cpu-jobs 1 or the sequential launcher below. This is an alternative to the parallel command. Both use the same plan. To limit processes within an individual collector, reduce its worker pool while preserving the partition count, seed schedule, tasks and candidates.

```bash
.sim/bin/python training/rebuild.py --libero "$BUILD_ROOT/scenes" --work "$BUILD_ROOT/run" --gpu-python "$FIT_PYTHON" --gpu 0
```

## 4. Evaluate the new export

Use the evaluation environment and assets from [INSTALL.md](../INSTALL.md) in a separate process. The exported directory includes the controller, evaluation entry point and summarizer. Its policy reads only the newly generated checkpoints and configuration. Each new build should be scored on its own. GPU scheduling, numerical libraries and contact dynamics can affect trajectories.

```bash
.venv/bin/python "$BUILD_ROOT/run/rebuilt/run.py" --libero-root "$PLUS_ROOT" --output "$BUILD_ROOT/native" --devices 0,1 --workers 2
.venv/bin/python "$BUILD_ROOT/run/rebuilt/summarize.py" "$BUILD_ROOT/native" --out "$BUILD_ROOT/summary"
```

The simulation and fitting jobs ran in an isolated environment with preinstalled packages. The public launchers use the same job scripts, arguments and dependency order with configurable directories. The installation commands above describe the equivalent setup on a fresh host. Per-job outputs and progress markers are in the run directory under out/, samples/ and logs/. For a partial build, use --resume with its original settings.

## Training stages

Use the sequential launcher’s `--stage` with a stage name from the table below to run only that part after its dependencies exist. Use `--resume` with the same work directory to skip jobs already marked complete. The launcher refuses to replace existing output records. The export step creates a new `rebuilt/` with its own model, controller code, suite registry, evaluator and summarizer. If export already exists, use the existing export or a fresh build directory. The provided checkpoint files and Plus episode records are not read during source fitting.

| Stage | Input and operation | Output |
| --- | --- | --- |
| `calibrate` | Run 400 item-grasp trials and 960 spatial trials | Contact heights, rim grasps and camera poses |
| `vision` | Render two sets of perturbed scenes and fit one CNN per visual group | Seven initial detectors and seven texture-trained detectors |
| `search` | Compare actions from the same state in eight batches | Shared trajectory prefixes, alternative continuations and outcomes |
| `labels` | Combine stage history, role, object locations and outcomes | Five handoff datasets in NPZ format |
| `ranking` | Fit candidate and handoff scores from the recorded trials | Three sets of motion priors and scorers |
| `development` | Compare motion sets in original LIBERO | Three sets of 480 closed-loop episodes |
| `priors` | Select priors from development outcomes and register the final CNNs | Motion priors and visual model registry |
| `branches` | Fork after missed grasps and insertions | Regrasp, inclined-grasp and insertion trials |
| `heads` | Train recovery and insertion experts from branch outcomes | Scores, model weights and assembled configuration |
| `export` | Combine weights, calibration, programs and registry | A standalone controller and evaluator under `rebuilt/` |

The 60 jobs in [plan.json](plan.json) specify the script, ordered arguments and device type for each step before export. [inputs.csv](inputs.csv) lists the recorded training inputs using the relative paths and descriptive job names of this release. Intermediate development jobs also create temporary files. The launcher sets `SCENE2EXPERT_JOB` to the output name. For CPU simulation it sets `SCENE2EXPERT_GPU=-1` and clears the visible CUDA devices.

### Images and labels

[First-stage rendering](src/s2e_render_keypoints.py) produces 240,300 training frames. [Second-stage rendering](src/s2e_render_surface_masks.py) produces 197,100 more. Each stage supplies 12,800 separate diagnostic frames. Some samples are static scene interventions used for keypoint supervision. They do not count as stable physical trajectories or demonstrations.

The arrays contain geometric labels in metres (xyz), pixels (uv), camera origin and rotation (center, matrix), simulation joint state (qpos), the wrist image (rgb, uint8 128 × 128 × 3), reset seed, perturbation level and view. A missing label is NaN. Second-stage images also include the training-only surface mask. Every input shard is linked to its source group, split, seed and frame count.

**Height calibration.** The first training stage computes the median world-frame height of each keypoint channel over its available source labels. Each CNN checkpoint stores this vector as `z`, measured in metres. The training log calls it `keypoint_heights_m`. These constants define the planes used to project wrist-image pixels into the world. The controller receives no depth map or per-episode object height from the evaluation simulator.

[Stage one](src/s2e_train_keypoints.py) initializes seven CNNs randomly. [Stage two](src/s2e_train_textures.py) starts from the corresponding first-stage checkpoint and retains the source median channel heights. The second stage generates procedural surface textures during sampling, retaining the original background with 22% probability. Augmentations include pose, appearance, exposure, noise, blur and local illumination. AdamW uses OneCycleLR with respective peak rates 0.002 and 0.00085. The batch size is 80. The two stages sample **5,384,000** training images in total, including repeated draws. Supervision is weighted binary cross-entropy on Gaussian keypoint targets. We use the final checkpoint from each stage.

### Physical search and selection

[Source collectors](src/s2e_search_initial_motions.py) fork from the same live simulated state for alternative actions. Randomization includes object and manipulator pose, friction, inertia, damping, localization error and deliberate execution disturbances. Training may replace a detector measurement with noisy geometric truth. Separate branches keep successful and failed attempts, actual commands and outcomes. Injected errors provide difficult states. They are not positive targets for copying a motion.

After excluding motions outside the final candidate set, 1,915 parent states and 32,736 branches enter [the final ranking fit](src/s2e_fit_motion_ranker.py). A binary target supervises each tried candidate. Unobserved choices receive zero loss weight. The two [handoff datasets](src/s2e_label_handoffs.py) contain 31,712 hold and 26,704 release examples. Parent seeds group related continuations. Diagnostics use held-out seed groups before refitting on the entire eligible source pool. Source task types can occur in both folds.

We compared three candidate sets in original LIBERO. The [prior selection rule](src/s2e_select_priors.py) fixed the upper-drawer motion described in [the method](../../docs/METHOD.md). We used the baseline recovery model only during development. The deployed regrasp network trained on the 9,184 branches listed below.

| Additional branch set | Parents | Choices per parent | Branches | Target |
| --- | ---: | ---: | ---: | --- |
| [Regrasp](src/s2e_train_regrasps.py) | 287 | 32 | 9,184 | 0.9 × subgoal + 0.1 × grip indicator |
| [Inclined regrasp](src/s2e_train_inclined_grasps.py) | 104 | 64 | 6,656 | Same weighting over the extended motion set |
| [Insertion follow-up](src/s2e_train_insertions.py) | 120 | 25 | 3,000 | Whole-episode success |

During [regrasp collection](src/s2e_collect_regrasps.py), some initial grasps are offset 26–58 mm. Training can substitute simulator coordinates with 2 mm standard deviation of added noise for a fresh measurement. The grip indicator is the measured post-lift gap above 4 mm. The first role can receive subgoal credit for a release near its destination with evidence of grip, while the final role uses episode success. These are training labels only. The seating prior is the per-candidate mean success. Fivefold estimates keep all continuations of a parent together. Each deployed model then refits on all source parents.

### Training and evaluation boundary

The neural training pipeline uses original LIBERO scenes and synthetic perturbations. Public LIBERO-Plus instructions informed the language rules, and pilot results influenced the choice to work on surface appearance and recovery. The deployed policy receives no benchmark outcome or hidden scene state. See the [development history](../../docs/METHOD.md#development-boundary) and [controller interface](../../docs/PROTOCOL.md#controller-interface).
