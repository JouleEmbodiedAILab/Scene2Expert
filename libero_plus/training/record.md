# Source training record

All 60 jobs ran in an isolated Linux workspace. The original LIBERO archive identified revision 8f1084e3132a39270c3a13ebe37270a43ece2a01. The training inputs came from the four original task suites, their assets, simulator code and the programs under training/src. We used neither demonstration trajectories nor precomputed task states. Evaluation used a separate installation of LIBERO-Plus.

| Stage | Observed input or output |
|---|---|
| Wrist detection | 240,300 initial training frames and 197,100 additional training frames |
| Visual diagnostics | 25,600 held-out frames |
| Motion ranking | 1,915 parent states and 32,736 evaluated choices |
| Stage decisions | 31,712 hold and 26,704 release labels |
| Regrasp selection | 287 parent states and 9,184 trials |
| Inclined regrasp | 104 parent states and 6,656 trials |
| Insertion | 120 parent states and 3,000 trials |
| Final export | Seven CNNs plus six MLPs, calibration and priors |

The two visual training stages draw 5,384,000 image samples with replacement from the 437,400 generated training frames. The 29.65 GB of sample files include the simulator trials and image shards. Diagnostic labels do not serve as observations at deployment.

Training started at 05:11:46 UTC on January 1, 2027. The assembly step completed at 06:14:16 UTC. The two fitting devices shared the work with concurrent generation jobs. The timing covers the build on a provisioned host. It excludes environment preparation, evaluation and packaging.

[Job record](completed.csv) · [Source file inventory](inputs.csv) · [Visual training schedules](vision.csv) · [Recorded visual diagnostics](visual_metrics.csv) · [Build instructions](README.md)

The release exports the model by combining the learned registry with height calibration and selected rim grasps. The inference code, registry and numerical model files are the files used for the reported episodes. The public build launchers expose paths and devices as command-line options in place of the isolated host's mounts. We exercised the complete generation, training and evaluation workflow. We did not repeat a second 60-job fit using the packaged launchers on a newly provisioned machine.
