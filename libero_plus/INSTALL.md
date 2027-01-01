# Running Scene2Expert on LIBERO-Plus

The measured configuration uses Linux x86-64, CPython 3.10.12, NVIDIA EGL, and a 128 × 128 image from each of two cameras. Each process needs access to a device that can create an OpenGL context. Neural inference runs on the CPU. The reported experiment used an existing installation. A clean-machine build with these commands has not been exercised.

Start at the root of the Scene2Expert repository. Run the setup and evaluation commands in the same shell.

## Benchmark code and assets

Use the [official LIBERO-Plus source](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) and the [official asset distribution](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main). Follow the upstream access and attribution terms. Place the benchmark in its own directory. The commands below use the revision recorded in the source archive.

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git ../LIBERO-plus
git -C ../LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
export PLUS_ROOT="$(realpath ../LIBERO-plus)"
cd libero_plus
```

Obtain `assets.zip` from the distribution above. Extract it separately. If it contains nested directories, use the innermost directory named `assets` that contains the resource tree. Put it at `$PLUS_ROOT/libero/libero/assets` or link that directory there. Leave the supplied `bddl_files`, `init_files` and `benchmark` directories in place. No demonstration or RLDS archive is needed to run the controller.

## Runtime

Install NVIDIA driver and EGL support for the host. The command below lists system dependencies on a Debian-family distribution. ImageMagick and Wand are important for native sensor perturbations.

```bash
sudo apt-get install libegl1 libgl1 libglvnd0 libexpat1 libfontconfig1-dev libpython3-stdlib libmagickwand-dev
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-overlay.txt
python -m pip install --no-deps -e "$PLUS_ROOT"
```

The overlay follows the measured installation. OpenCV 4.12 metadata on Python 3.10 requests NumPy 2, while the simulation stack used NumPy 1.26.4. Installing that overlay without dependency resolution preserves the imported versions and avoids installing two OpenCV builds. The version pins cover evaluation. The runner imports the benchmark from the supplied checkout and writes its LIBERO configuration under the output directory.

## Commands

Run these commands from `libero_plus/`. Use an empty output directory for a new run. Use the same directory again to resume that run. A JSON record is written atomically after each variant. A saved failure or exception is a completed attempt. Resume skips all completed attempts. The per-variant lock is released by the OS if a process exits.

```bash
python run.py --libero-root "$PLUS_ROOT" --suite Long --id 710 --devices 0 --output runs/one
python run.py --libero-root "$PLUS_ROOT" --devices 0 --workers 1 --output runs/native
python summarize.py runs/native --out runs/report
```

The default run evaluates all four suites. IDs start at 1 inside a suite. `--workers` is the number of simultaneous workers per listed EGL device. For a multi-GPU system, supply a comma-separated list of available **EGL ordinals**, for example `--devices 0,1`. EGL device numbers can differ from CUDA device numbers. The two orders were reversed on the evaluation host. Increase parallelism only if CPU, RAM, graphics memory and storage permit it. The controller does not require network services, a cloud queue, operator actions during an episode or a robot.

For the bundled results table, use `python summarize.py results/episodes.csv --out report`. The summarizer works with the Python standard library and does not start a simulator.
