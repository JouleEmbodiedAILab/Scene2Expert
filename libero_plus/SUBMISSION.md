# Scene2Expert — Compiling Embodied Intelligence into Tiny Neural Experts

Kangyun Zhou, JouleLeap

## Proposed LIBERO-Plus entry

**Scene2Expert** completed **9,768 of 10,030 native episodes (97.39%)**. The unweighted mean across seven perturbation categories was **97.50%**. Each public variant received one attempt. Both unmatched instructions count as failures.

| Camera viewpoints | Robot initial states | Language instructions | Lighting | Background textures | Sensor noise | Object layout | Pooled total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100.00% | 99.55% | 95.45% | 99.12% | 99.54% | 100.00% | 88.85% | **97.39%** |

## Method

An offline agent acts as an **embodied intelligence compiler**. GPT-6.3 Astra generated training data in the original LIBERO simulator, trained seven visual CNNs and six MLPs, and wrote the task programs and geometric control rules. We ran all 60 build jobs in an isolated workspace with no human demonstrations or existing weights. The [training recipe](training/README.md) includes all data generators.

The controller has **1,826,976 neural parameters**. Each episode uses one CNN and a subset of the MLPs. The suite and instruction select a program. **Wrist RGB, end-effector pose and finger positions are the only live observations used for control.** The program uses fixed calibration and height estimates learned from source simulation. It never receives depth maps, segmentation masks, true object poses, contact flags or rewards. It runs locally without an agent or online simulation search. The camera-viewpoint result reflects the use of wrist imagery while the external viewpoint changes.

## Comparison conditions

We propose listing Scene2Expert as a **suite-conditioned hybrid controller built by an offline agent**. It encodes the roles, contact strategies and calibrated geometry of 40 known task families. Its rule-based parser incorporates vocabulary from public LIBERO-Plus paraphrases. A 560-episode public pilot informed work on texture augmentation and error recovery. The controller was frozen before the full evaluation, which included those variants.

Please retain these conditions alongside the result. If the main track requires an end-to-end policy or excludes development on public variants, we welcome consideration in a separate systems category.

[Technical report](../docs/Scene2Expert.pdf) · [Training recipe](training/README.md) · [Run instructions](INSTALL.md) · [Per-episode results](results/episodes.csv) · [Protocol](../docs/PROTOCOL.md)
