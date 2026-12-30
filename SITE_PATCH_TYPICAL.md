# Does preserving variation inside a healthy range help?

The [balanced edit test](SITE_PATCH_SPECIALISTS.md) found that many simulated replacements gave the network zero signal throughout its 5 by 5 field of view. Calling those pixels healthy during training reduced structural Dice. This experiment keeps the training labels and changes the information available to the classifier.

Imagine a location with normal brightness ranging from 60 to 100 and an average of 80. The range features give both 80 and 90 zero brightness excess. The added features measure how far each is from 80, divided by the usual variation at that location. We take absolute deviations for all 12 color and texture measurements, with a minimum standard deviation of three feature units to handle near-constant regions. We apply the same log transform as for range features.

## Controls

Each held-out product supplies healthy references and validation photos. The other four products supply the synthetic training crops using the balanced schedule. Their last 48 healthy photos are excluded from both reference estimates. The two classifiers have 24 inputs, identical initial weights and the same 240 training updates. Only one receives the 12 additional measurements. The control receives zeros in their place. This control has different initial weights from the earlier 12-input model, so comparisons with that model also reflect initialization and input width.

Both detectors can start a warning using the same direct projection rule. They can also start one when their local average score exceeds all healthy validation averages. Each outline grows through connected locations above zero and the healthy median. We exchange starting locations between the two networks to measure how much the result depends on the outline. The two union variants share exactly the same starting locations.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_patch_ranges --typical "${roots[@]}"
python -m unittest tests.test_site_patch_typical tests.test_site_patch_specialists tests.test_site_patch_ranges tests.test_site_grid_resolution tests.test_site_transfer_residual
python - "${roots[@]}" <<'PY'
from pathlib import Path
import sys
import numpy as np
from normal_parts import site_patch_typical as study

for root in map(Path, sys.argv[1:]):
    train = np.stack([study.gr.read_grid(p) for p in sorted(root.glob("train/good/*.png"))])
    print(root.name, (100 * study.audit(train)).round(3))
PY
```

The audit compares each synthetic edit with the correct unmodified photo after rotating the source order. It counts positive training pixels whose entire 5 by 5 neighborhood within the sampled crop is identical in the two representations of that photo, one before and one after editing. This includes nonzero observations that did not change. Rows give ranges alone and ranges with distances. Columns give color shifts, within-photo moves and cross-photo replacements.

## Results on 1,568 photographs

Pairs give seeds 42 and 7. The six rows follow command output order. Range uses the zero-padded input. Distance uses both kinds of evidence. A hit means at least one correct pixel and says little about outline quality. Pooled Dice includes healthy predictions. We ran the comparison on cached grids, range features and balanced crops and the audit on the healthy training grids.

| Starts → outline | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical hits / 561 | Structural hits / 432 | Healthy alerts / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Range → range | 28.466 / 20.353 | 21.358 / 12.904 | 27.728 / 19.554 | 152 / 131 | 98 / 90 | 8 / 7 |
| Distance → distance | 29.009 / 19.575 | 17.248 / 9.855 | 27.823 / 18.317 | 168 / 125 | 98 / 87 | 8 / 7 |
| Distance → range | 30.364 / 19.742 | 21.538 / 12.918 | 29.440 / 19.007 | 169 / 125 | 99 / 84 | 8 / 7 |
| Range → distance | 26.981 / 20.163 | 17.063 / 9.878 | 25.982 / 18.833 | 151 / 131 | 97 / 93 | 8 / 7 |
| Either → range | 30.382 / 20.711 | 21.152 / 13.812 | 29.427 / 19.978 | 173 / 137 | 100 / 92 | 9 / 8 |
| Either → distance | 29.043 / 20.499 | 17.053 / 10.695 | 27.842 / 19.232 | 172 / 137 | 99 / 95 | 9 / 8 |

Holding both sets of starts fixed, growing through range scores raised pooled structural Dice by 4.099 and 3.117 points over growing through distance scores. The mean structural scores were 10.550 / 9.380% for range outlines and 11.337 / 9.276% for distance outlines. The pooled result does not imply consistently better individual outlines.

Compared with the matched range control, either start with range outlines gained 21 / 6 logical hits and two structural hits per run at the cost of one additional healthy alert. Mean combined Dice rose from 13.234 / 11.068% to 14.489 / 11.464%. Using two models costs more than using one. The earlier narrower balanced model with median growth reached 27.709 / 30.087% pooled combined Dice, so this is not a consistent gain over that baseline. This retrospective comparison leaves the default detector unchanged.

## Which synthetic changes disappeared?

The table gives the percentage of edited crop pixels whose observed neighborhood matched their original healthy neighborhood exactly. The last column covers all three operations separately.

| Product | Range only, color (%) | Range only, move (%) | Range only, replacement (%) | With distances, each operation (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 0.000 | 1.965 | 3.392 | 0 |
| Breakfast box | 0.449 | 0.068 | 10.026 | 0 |
| Screw bag | 0.000 | 2.552 | 15.167 | 0 |
| Splicing connectors | 0.050 | 4.707 | 3.679 | 0 |
| Pushpins | 0.000 | 0.655 | 22.102 | 0 |

The earlier zero-input audit included clean locations with nonzero evidence that disappeared after replacement. This paired test measures a different failure, identical observations before and after the edit. The added distances eliminated that failure in these particular synthetic crops. Even a tiny feature difference counts, so the test cannot establish that the edited region is distinguishable from ordinary variation across healthy photos.

## What happens when the original model is silent?

For a second comparison we preserved every nonempty prediction of the earlier 12-input balanced mixed classifier with median growth. We replayed the same ordered photographs using `pr.fill_empty(balanced[:, 1], typical[:, [0, 1, 4]])`. Here `pr` is the patch ranges module, and the arrays contain predicted area, reference area and intersection for each photo and variant from `--balanced --specialists` and `--typical`. Only the predicted area determines whether to use the fallback. The reference areas agreed throughout.

| Fallback | Logical hits | Structural hits | Mean combined Dice (%) | Pooled combined Dice (%) | Healthy alerts |
|---|---:|---:|---:|---:|---:|
| None | 148 / 163 | 105 / 109 | 13.595 / 13.283 | 27.709 / 30.087 | 9 / 9 |
| Range | 158 / 164 | 107 / 110 | 14.085 / 13.320 | 27.932 / 30.061 | 11 / 11 |
| Distance | 175 / 166 | 108 / 110 | 15.027 / 13.404 | 28.663 / 30.095 | 11 / 11 |
| Either start with range outlines | 176 / 166 | 109 / 110 | 15.045 / 13.427 | 28.672 / 30.149 | 12 / 11 |

Using distance alone as the fallback gained 17 / 2 logical hits over the equal-width range fallback with the same number of healthy alerts. The gain depended heavily on initialization. Across all six standalone variants and all fallback variants, both runs still missed every one of the 137 logical screw bags. The model sees only local changes. It has no comparison between the number and types of parts across the entire bag. This makes learned inventory a higher priority than further outline tuning for that failure.
