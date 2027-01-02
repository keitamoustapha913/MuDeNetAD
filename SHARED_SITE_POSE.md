# Does removing material change where a part seems to be?

Imagine a pin lying still in a tray. If one side breaks off, the center of the remaining shape moves. Its apparent long axis can also turn. The [earlier body network](SHARED_SITE_BODY.md) saw cuts after alignment during training. At inspection time the system aligns whatever is left. That difference can make intact edges appear damaged.

## Two controlled comparisons

We used the same count check on all five products. Only pushpins qualified. Each seed uses the same 1,440 aligned components from 96 healthy training images and 1,035 components from 69 healthy validation images. No real damage masks enter training or alarm calibration.

* **Alignment during training.** The original repair model learns on cuts in an already centered silhouette. Shift recomputes the center from the remaining material. Pose also rotates the remaining material onto its principal axis. The [alignment code](normal_parts/shared_site_pose.py) transforms the healthy target with exactly the same coordinates as the damaged input. This keeps the missing part in the right place relative to what remains. All three models see the same synthetic cuts, initial weights and optimizer settings within each seed.
* **Selecting a component.** The average silhouette raised fewer healthy alarms in the earlier experiment. Here we can let the average decide whether to raise an alarm and which component to examine, then let a neural model draw the outline for that same component. We compare this with using each model for both decisions. Each alarm must exceed its own largest squared error on healthy validation trays.

We also report each body prediction combined by pixel union with the same [exterior predictor](SHARED_SITE_COMPLETION.md) and [position model](SHARED_SITE_BACKGROUND.md). These are separate experimental detectors. The shared inspector stays unchanged.

## What simulated cuts changed

We generated 776 random cuts on validation components with one fixed random seed, excluding the quarter assigned zero cut fraction. Those healthy photos also supplied alarm calibration. We measured the shift from each intact center, and the magnitude of the remaining shape's angle relative to the aligned horizontal axis. Median displacement was **2.634 pixels on a 52 by 52 crop** and the median angle was **4.641 degrees**.

For this diagnostic we aligned both the damaged input and the original target using the surviving shape's center and angle. We compared the absolute reconstruction difference with the true removed pixels at crop resolution, without an alarm threshold.

| Method | Simulated cut Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Average | 20.348% | 20.348% |
| Original repair | 22.404% | 22.493% |
| Shift | 51.743% | 56.835% |
| Pose | 46.855% | 68.685% |

## Real test photos

Each pair shows seeds 42 and 7. These are combined predictions on 310 pushpin photos. A hit means at least one correctly highlighted pixel. The mean gives each damaged tray equal weight. Pooled scores include healthy false positives.

| Alarm and outline | Structural Dice | Mean structural Dice | Hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Average for both | 25.632 / 24.506% | 10.980 / 10.671% | 31 / 30 | 0 / 1 |
| Original repair for both | 26.308 / 25.052% | 11.938 / 11.376% | 31 / 30 | 4 / 3 |
| Average selects, original repair draws | 26.505 / 25.147% | 11.981 / 11.432% | 31 / 30 | 0 / 1 |
| Shift for both | 30.784 / 29.102% | 16.690 / 16.078% | 28 / 28 | 4 / 6 |
| Average selects, shift draws | **31.017 / 29.549%** | **16.798 / 16.209%** | 30 / 30 | 0 / 1 |
| Pose for both | 30.438 / 28.585% | 16.353 / 15.562% | 27 / 28 | 2 / 7 |
| Average selects, pose draws | 30.609 / 29.140% | 16.377 / 15.655% | 27 / 30 | 0 / 1 |

With the average selector held fixed, recentering improved structural Dice by 4.512 and 4.402 percentage points over the original repair model. Adding rotation did not improve real results. The average selector with shift training reached 78 of 91 logical defects in each run, with logical Dice of 85.178 / 85.019% and combined Dice of 84.529 / 84.323%.

The gain comes from better overlap on relatively few damaged trays. Both runs still missed 51 of 81. These results are retrospective and the only eligible product was pushpins. A detector that relies on the surviving colored shape also cannot reconstruct a component that goes entirely undetected.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_pose_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_pose_results.txt) uses the [earlier score columns](SHARED_SITE_COMPLETION.md#reproduction). Cut rows give sample count, median displacement, median angle and pooled simulated Dice for average, original repair, shift and pose. Each score row names the selector followed by the outline model. The add suffix includes the exterior and position masks. Other rows evaluate body masks alone.

Three runs produced byte-identical reports, including one after refactoring the scorer. All eight comparable baseline rows matched the earlier body study.
