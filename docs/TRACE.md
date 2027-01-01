# How Scene2Expert recovered a missed grasp

The robot had to place the butter and cream cheese in a basket. After it moved the butter, its fingers closed almost completely on the next grasp. A second wrist image changed the estimated position of the cream cheese. The controller tried a tilted approach and completed the task.

This walkthrough uses Long 710 from the scored evaluation. The policy received the suite, instruction, wrist images and robot measurements. The simulator supplied the camera-viewpoint perturbation. No recorded actions or object poses were supplied to the policy.

Run these commands from `libero_plus/` after following the [installation instructions](../libero_plus/INSTALL.md).

```bash
python run.py --libero-root "$PLUS_ROOT" --suite Long --id 710 --output test --devices 0
python summarize.py test --out table
```

Use an available EGL device on your machine. The [recorded episode](../libero_plus/examples/Long_0710.npz) used seed 0, initial-state index 0 and ten settling actions. The parser selected family 6 in the Long suite. The motion ranker chose candidate 25.

| Policy step | Measurement | Decision |
| ---: | --- | --- |
| 21 | First wrist observation, cheese XY (99.31, −181.94) mm and butter XY (49.20, 57.70) mm | Approach the butter |
| 107 | Hold score 0.99983, gap 38.95 mm | Continue carrying |
| 138 | Release score 0.96738 | Continue the two-item program |
| 265 | Hold score for the second object 2.10 × 10⁻⁸, gap 1.08 mm | Return to the survey view |
| 288 | Revised cheese XY (97.24, −195.70) mm, confidence 0.833 | Accept the position and choose regrasp candidate 42 |
| 388 | Hold score 0.99988, gap 41.99 mm | Carry the second item |
| 447 | Last submitted action opens the gripper | The simulator returns `reward=1` and `done=1` |

Regrasp candidate 42 tilts the wrist by 0.43 rad about world Y, shifts the grasp by +2.5 mm in world X and increases its height by 5 mm. The inclined-grasp expert selected it from 64 candidates. In total the episode took 448 policy actions and 458 environment steps. The recorder stored images at −10, 0, 21, 288 and 448. The policy requested wrist images only at 21 and 288.

## One command in full

At step 21, after measuring the butter in wrist RGB, the controller generated a target above it. Values are rounded to six decimal places. See the [interface specification](PROTOCOL.md) for units and order.

```text
proprio before  [-0.093287, 0.000029, 0.923283, 0.999991, 0.000135, -0.004196, -0.000095, 0.039546, -0.039518]
goal            [ 0.049196, 0.057702, 0.619195, 1, 0, 0, 0, -1, 31, 3.5, 0.9]
action sent     [ 0.99, 0.99, -0.99, -0.000665, -0.029376, -0.000948, -1]
reward, done    [0, 0]
proprio after   [-0.088202, 0.005406, 0.922803, 0.999956, 0.002264, -0.008938, -0.001897, 0.039588, -0.039521]
```

Inspect the stored numerical trace without a simulator.

```python
import numpy as np

with np.load("examples/Long_0710.npz", allow_pickle=False) as trace:
    j = 21 + 10
    print(trace["stage"][j], trace["proprio"][j])
    print(trace["goal"][j], trace["action"][j])
    print(trace["feedback"][j], trace["proprio"][j + 1])
```

This example illustrates how the controller selects a retry. A paired trial would be needed to measure its effect on success.
