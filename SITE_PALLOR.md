# Which bright marks have lost their usual color?

Three damaged bottles still had completely empty predictions after the [fine texture check](SITE_GRAIN.md). A tear and a small mark on the lower label looked pale. Brightness alone was unreliable because strong highlights also appeared on healthy glass. Reversing the dark-detail comparison found neither mark. At a fixed camera location normal label motion could put several different materials under the same pixel.

## Learning on moving parts

The optional check takes each independently tracked frame from [the material model](SITE_BLEND.md). Only the bottle collection provided those frames in the earlier five-product runs. We locate each part by template matching and keep a padded patch if it fits and passes the track's healthy match limit. Each frame has its own model. No product name or label coordinates enter the new stage.

After smoothing over three pixels we measure the spread between the highest and lowest color channels. A gray patch has zero spread. We compare three estimates of the expected spread.

* **Local** uses the average spread in a 17 by 17 window.
* **Linear** predicts spread from that average, average brightness in the same window and brightness at the pixel.
* **Neural** uses the same inputs and a hidden layer of 24 units.

Brightness is the maximum channel. The window includes the center. For each frame we sample 256 positions per healthy training image and regress the observed color spread. Each predicted shortfall is weighted by brightness. At every aligned position we subtract its healthy training mean plus two standard deviations. The maximum remaining score across training and validation sets the threshold for each method and frame.

A joint alarm needs a local and a learned score above their limits at the same pixel. To outline the surrounding damage, select the ten closest healthy training patches by mean absolute frame difference. At each pixel measure the distance to the closest of those examples in color space. Keep connected regions touching an alarm above a quarter of the median distance at the alarm pixels. The search stays inside the learned frame. We preserve all earlier nonempty warnings.

The choice of color measure, window, thresholds, agreement rule and connected regions is engineered. Benchmark errors informed these decisions. A weak template match can prevent inspection, and damage outside the tracked frames can remain invisible.

## Real-photo replay

We refit both frame profiles with 335 training images and 54 validation images for each seed. We checked every bottle with an empty incoming prediction and retained earlier counts elsewhere. The previous count of zero uniquely specifies the empty mask. Other collections kept their earlier records pending a full evaluation.

| Method | Bottle 070 Dice | Bottle 072 Dice | Additional healthy alarm |
|---|---:|---:|---|
| Previous | 0% | 0% | — |
| Local | 83.72% | 91.97% | 033 |
| Linear | 83.20% | 91.97% | 077 |
| Neural | 83.20% | 91.78% | 077 |
| Local and linear | 83.00% | 91.97% | None |
| Local and neural | 83.00% | 92.15% | None |

Both seeds gave the same table. Local and neural agreement recovered 105 of 144 annotated pixels with 109 predicted on 070, and 270 of 310 with 276 predicted on 072. The neural version added one correct pixel on 072 compared with linear agreement. The clearest benefit came from avoiding the two different healthy alarms. Bottle 018 still had no overlap.

| Metric, seeds 42 / 7 | Previous | Local and neural |
|---|---:|---:|
| Mean structural Dice per damaged bottle | 75.11 / 75.17% | 76.97 / 77.03% |
| Structural misses across five products | 26 / 28 | 24 / 26 |
| Mean structural Dice across 432 damaged photos | 72.91 / 72.57% | 73.31 / 72.97% |
| Mean combined Dice across 993 defective photos | 80.43 / 80.16% | 80.61 / 80.33% |

All 15 pooled goals still pass. Logical and healthy predictions were unchanged with agreement. The replay uses the development benchmark. A fresh complete run and blind testing remain open.

## Artificial color loss

On each eligible healthy test photo we chose a random interior disk on one tracked part, set all three channels to the brightest original channel at each pixel and located both parts again. The radius is one twelfth of the square root of the frame area, rounded to the closest pixel. One lower frame failed initial registration. We ran the check alone with an empty incoming mask. Mean Dice includes misses.

| Method | Upper frame hits of 94 | Upper mean Dice | Lower frame hits of 93 | Lower mean Dice |
|---|---:|---:|---:|---:|
| Local | 83 / 83 | 87.33 / 87.33% | 88 / 88 | 89.22 / 89.22% |
| Linear | 73 / 73 | 76.89 / 76.89% | 85 / 85 | 86.05 / 86.05% |
| Neural | 70 / 78 | 73.70 / 82.00% | 84 / 86 | 84.95 / 86.99% |
| Local and linear | 69 / 69 | 72.66 / 72.66% | 85 / 85 | 86.20 / 86.20% |
| Local and neural | 66 / 74 | 69.47 / 77.76% | 83 / 86 | 84.18 / 87.13% |

Agreement reduced sensitivity to artificial edits. Training initialization also mattered more on the upper frame. The disks do not reproduce the full range of real damage.

## Reproduction

```bash
python -m normal_parts.site_pallor_check "$JUICE"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --pallor
python -m unittest tests.test_site_pallor tests.test_site_blend tests.test_site_motif tests.test_site_correspond_flags
```

Expected sorted JSON count digests for `pallor_joint_neural` use the [exposure convention](SITE_EXPOSURE.md#fresh-five-product-verification).

| Seed | SHA-256 |
|---|---|
| 42 | `fb1ede0eca3c71cf9c0b35cc8d8d7b76fc2a16f819f46b2c31e146018339d60a` |
| 7 | `a4a10360f8e6ac5c3783e9273e09c5caff1a2ab7c6bf997d4506c4a642733a3e` |
