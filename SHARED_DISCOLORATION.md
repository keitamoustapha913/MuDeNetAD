# Detecting changes in the material around a familiar component

The [orientation study](SHARED_ORIENTATION.md) left a large source of error on juice bottles. In some photos the liquid changed color only near the neck. In others the change extended through most of the bottle. A single average color can hide the first problem and a broad outline can exaggerate it.

## Learning from healthy examples

We keep the earlier component positions and appearance groups. Only the bottle collection qualifies. For every registered training photo, we remove the two recognized label areas from the learned product outline. For each group we then estimate typical color and variation at each remaining location using only photos where that location is visible.

The features measure red minus green, green minus blue and mean brightness. We compare these values with the healthy reference in neighborhoods three, five and nine cells wide. Averages exclude the masked labels. At two scales we divide differences by local variation plus a fixed noise allowance. This reduces the influence of naturally variable areas.

A small neural network learns to distinguish healthy measurements from artificial color shifts. For each of the 96 training images, we draw two random directions in color space and change the image by 25 to 135 intensity units along each direction before clipping. Equal numbers of ordinary and shifted samples train the network. The shifts apply to whole images. At inspection time each location receives its own score.

## Deciding when to use the prediction

The translated local example and earlier patch classifier must agree about the variant. We retain the earlier result for known logical conflicts, very low color saturation, unfamiliar patches, absent parts or unusual component positions. This prevents a missing label from being interpreted as discolored liquid.

The number of cells above 0.8 must exceed the maximum on the healthy training and validation photos. Connected regions above 0.5 must cover at least a quarter of that maximum. The final version preserves earlier warnings more than two grid cells beyond the product body. These choices, the feature scales and the mask rules remain engineered. The distance control uses two normalized color differences without brightness or neural learning, with score thresholds 1.5 and 1.3 and its own healthy count limit.

This is a retrospective experiment. We chose the problem and reviewed design choices using test failures. Training and calibration used healthy images and their synthetic modifications.

## Bottle results

Each pair shows seeds 42 and 7. Healthy alarms stayed at six of 94.

| Method | Logical Dice | Structural Dice | Structural overlap out of 94 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 84.999 / 84.336% | 65.679 / 62.816% | 40 / 40 | 82.692 / 81.779% |
| Color distance | 85.250 / 84.729% | 73.956 / 74.782% | 42 / 42 | 83.874 / 83.604% |
| Synthetic shift network | 85.334 / 84.745% | 74.646 / 75.779% | 42 / 41 | 83.975 / 83.703% |
| Preserve external warnings | 85.296 / 84.736% | 74.862 / 75.861% | 42 / 41 | 83.967 / 83.701% |

The final method improved pooled structural Dice by 9.183 / 13.045 percentage points. The distance control accounted for most of this improvement. It also scored higher when each damaged photo counted equally, at 32.514 / 32.140% versus 32.224 / 31.507% for the final method.

On structural photos 044–057, pooled Dice rose from 69.6 / 62.9% to 85.5 / 86.0%. The final method still made the outline worse on photo 019, falling from 61.4 / 60.4% to 56.3 / 58.0%. Neither run marked any pixels on photos 058–084, where the damage often affects the label itself. Those areas are excluded from this material check.

## Reproduction

The report refits the previous inspector on bottles, checks its pooled metrics and counts and evaluates all controls on the same images. The other four collections decline the check and reuse archived scores. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_discoloration_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_discoloration_42.txt) · [Seed 7 report](shared_discoloration_7.txt)
