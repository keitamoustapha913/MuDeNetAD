# How far does a change extend?

The [neighborhood model](SHARED_WINDOWS.md) often replaced a broad connector warning with a small patch. In some cases, such as logical connector 059, the annotation covers all 204,800 pixels. The medium window covered 54,515 / 56,602 pixels at seeds 42 / 7. A local score can miss the extent of an assembly error.

## Learn from artificial changes

We trained a [convolutional network](normal_parts/shared_extent.py) to predict changed pixels from the three local deviation maps. For each of 176 healthy validation photos of bottles, boxes and bags, we made three edits to the encoded features. We shifted features from another photo of the same product and blended them into a random rectangle. Every fifth example used the entire image. Every third example starting at index one used a constant donor patch. The training mask covers the rectangle even if some features changed very little. A control shifted the masks by one example. Both models used 360 updates with identical initialization and batch order per seed.

These source validation photos thus contribute to training. Pushpins and connectors supply their own healthy references and score calibration only. The network has no product input. The [runner](normal_parts/shared_extent_check.py) resizes predicted probabilities and thresholds them at 0.5. We saved per-photo counts for both models. The [report](normal_parts/shared_extent_report.py) replays earlier counts and selects one whole prediction using predicted areas only.

## Comparing choices

Standalone learned masks raised alarms on 409 / 442 of 575 healthy products. We therefore kept the earlier alarm decision. If the five-by-five window stays silent, retain the previous detector. Otherwise the experimental rule called contract uses the following choices.

- When both the earlier detector and the learned mask cover more area than the window prediction, preserve the earlier detector's mask.
- When the learned mask is smaller and nonempty, use it.
- Otherwise keep the window prediction.

The rule selects whole masks. It does not guarantee spatial containment. The report also tests replacing any active window, choosing the closest area, expansion only, preserving large masks without shrinking, and three policies based on a quarter of the image area. The last three assume constant resolution within each collection. We compared policies on the same benchmark, so the chosen rule is exploratory.

| Five products, seeds 42 / 7 | Pooled logical Dice | Mean logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Window first | 55.35 / 51.77 | 31.54 / 32.17 | 16.36 / 15.51 | 47.69 / 46.17 |
| Replace active window if learned mask exists | 56.34 / 52.48 | 32.35 / 33.32 | 15.48 / 13.75 | 47.19 / 45.33 |
| Contract with shifted training masks | 52.67 / 46.13 | 26.44 / 28.22 | 13.29 / 15.99 | 44.96 / 40.88 |
| Contract | 55.84 / 53.40 | 32.18 / 33.56 | 15.67 / 15.12 | 47.04 / 46.66 |

| Product | Logical Dice before | Logical Dice after |
|---|---:|---:|
| Juice bottle | 51.28 / 50.51 | 51.61 / 50.90 |
| Breakfast box | 52.86 / 47.41 | 52.79 / 49.50 |
| Screw bag | 83.97 / 84.25 | 83.97 / 84.25 |
| Pushpins | 28.07 / 25.48 | 28.08 / 25.53 |
| Splicing connectors | 35.86 / 34.35 | 37.84 / 40.46 |

Logical overlaps rose from 296 / 309 to 297 / 310 of 561, with one additional connector hit in each run. Healthy alarms stayed at 42 / 52. Connector Dice remained below the pre-window 44.88 / 53.33. Simply preserving larger prior predictions when the window covers a quarter of the image reached 44.24 / 53.73 on connectors but lowered pooled logical Dice at seed 42. The shifted control also beat the proposed connector score at seed 7. Evidence for the learned rule is stronger on aggregate logical Dice than on connectors alone. Structural Dice fell at both seeds. The default hybrid inspector remains unchanged.

## Reproduction

Run in the vision environment. The comparison checks the new counts, not bitwise mask identity.

```bash
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m normal_parts.shared_extent_check "$seed" "${roots[@]}" | gzip -n -9 | base64 | cmp - "shared_extent_$seed.txt" || exit 1
done
python -B -m normal_parts.shared_extent_report "${roots[@]}"
python -B -m unittest tests.test_shared_extent
```
