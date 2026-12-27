# When do repeated centers represent places or moving parts?

The [shared spatial model](BLOCK_EXTENT.md) admitted only eight and nine of 137 logical bag defects. Of those, only five and six outlines touched the defect. Even with the alarm removed, 61 and 56 proposals had no overlap. On pushpin trays the alarm missed 46 and 51 proposals with overlap, while 19 healthy trays raised alarms in both runs.

## Discovering sites from good photos

We repeated the [gradient center search](PEAK_SET.md) at twelve scales. A stable gap in strength suggested four centers on bags and fifteen on trays. The other three products failed the gap check. At least 95% of validation images must reproduce the proposed count.

We match each training photo's centers one-to-one to a template and update the template to the median positions three times. On validation, 99.61% of tray centers and 1.67% of bag centers were within one search radius of their assigned positions in the resized image. Our first rule required every center to match on 95% of photos. Only 65 of 69 trays passed. We revised the rule to require 95% of individual centers and checked whole-photo count reliability separately. This gave a stationary arrangement on trays and a mobile population on bags.

## Learning what fills a place

The stable centers on trays lie near compartment centers. A pin can be anywhere inside. Each pixel goes to its nearest site. The initial foreground examples are the 512 most changed locations relative to a temporal median on every fourth row and column of a good training photo. The median background supplies negative examples. Using negatives from the same real image still flagged 51 and 48 healthy trays.

A neural classifier learns a weight for each color. We encourage the sum of those weights to stay consistent across sites and photos, with a penalty for ambiguous weights. This uses color histograms of normal sites. A second network learns counts from zero, normal and paired normal amounts. We mark the estimated compartment if empty and the selected contents if overfilled. Compartment outlines are clipped using the median spacing. No pin color, grid dimensions, site coordinates or product names enter these decisions.

### Controlled comparison

We used 500 training steps in each control, with identical initial weights and sampling within each seed. Centering the three channels of each pixel removes additive brightness. Pairs show seeds 42 and 7. A valid photo has one predicted item in every site.

| Color features and loss | Valid out of 69 | Logical Dice | Mean logical Dice | Misses out of 91 | Alarms out of 138 |
|---|---:|---:|---:|---:|---:|
| Raw | 58 / 61 | 35.02 / 48.20 | 29.91 / 35.52 | 39 / 34 | 45 / 43 |
| Raw with area consistency | 69 / 68 | 87.31 / 87.17 | 67.53 / 65.45 | 15 / 15 | 30 / 20 |
| Centered | 69 / 69 | 85.33 / 87.77 | 63.20 / 67.13 | 15 / 14 | 10 / 8 |
| Centered with area consistency | 69 / 69 | 91.69 / 91.69 | 75.37 / 75.39 | 13 / 13 | 1 / 1 |

The last model reached 90.88% combined Dice in each run, but structural Dice was only 29.57% and 29.78%. It missed 68 of 81 damaged trays in each run. This remains an experimental inventory detector. The architecture assumes normally occupied sites of similar contents. Benchmark feedback informed the experiments and the choice of features.

## Reproduction

Use an array of the five dataset directories in Bash.

```bash
python -m normal_parts.site_set_check "${roots[@]}"
python -m normal_parts.site_set_check --contrast "${roots[@]}"
python -m normal_parts.site_mass_check "${roots[@]}"
python -m normal_parts.site_mass_check --chroma "${roots[@]}"
python -m normal_parts.site_set_results
```

## Checking the relationships between sites

The remaining 13 missed trays included absent dividers even when the expected quantity of pins was present. Using the same 15 learned centers as the occupancy model, the [separator model](TRELLIS.md) found 22 boundaries to check. It uses a median of normal-image color thresholds for registration. It learns the appearance of a strip between neighboring sites and compares it with nearby interiors. A missing boundary takes priority over an occupancy mask. This can hide a simultaneous count error.

Both neural scoring and the brightness contrast control recovered all 13 misses. Both gave identical pixel counts and left every healthy and physical prediction unchanged. Mean logical Dice rose to 87.51% / 87.53%. The evidence supports learning which strips should exist. It does not show an advantage from neural scoring over the contrast control.

## Moving inventories

When positions vary, the inspector checks whether a two-way split of compact parts reproduces the normal composition on at least 95% of validation images and beats shuffled training. A presence classifier must also reproduce the correct total on at least 95%. It then looks for two recurrent elongated lengths at varying angles. Bags passed these checks. The model found 115 and 171 pixel lengths and 166 training photos with strong examples of both.

The [mobile model](normal_parts/mobile_set.py) combines the compact count check with [dense length estimates](EXTENT_DENSE.md). A weak second elongated center and low material estimates from two networks together indicate a missing piece. The inspector then highlights the learned range of possible positions. Otherwise it checks compact types and then elongated lengths. A [fragment check](PARTIAL_PARTS.md) reconsiders compact alarms where all expected parts can still be found. This version directly uses the dense length outlines without the earlier vote across length detectors.

| Bag comparison | Pooled logical Dice | Mean logical Dice | Logical misses | Healthy alarms | Pooled combined Dice |
|---|---:|---:|---:|---:|---:|
| Spatial model | 0.25 / 0.57 | 0.20 / 0.35 | 132 / 131 | 1 / 1 | 1.00 / 1.32 |
| Moving inventory | 82.72 / 81.93 | 65.04 / 65.74 | 7 / 5 | 10 / 12 | 76.24 / 75.57 |
| With fragment check | 83.52 / 83.50 | 65.03 / 65.73 | 8 / 6 | 9 / 10 | 81.76 / 82.47 |

The fragment check lost one logical detection per seed. Its pooled gains reflect fewer large erroneous outlines. Physical Dice on bags dropped from 15.61% / 15.62% in the spatial model to 3.24% / 6.21% after routing. The system currently replaces the entire spatial prediction for products with a validated inventory. This sacrifices some damage detection.

## Across all five products

| Product | Logical Dice | Mean logical Dice | Logical misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottle | 57.37 / 57.44 | 43.43 / 42.13 | 53 / 56 | 1 / 1 |
| Breakfast box | 56.54 / 56.71 | 37.92 / 37.56 | 33 / 33 | 4 / 4 |
| Screw bag | 83.52 / 83.50 | 65.03 / 65.73 | 8 / 6 | 9 / 10 |
| Pushpins | 91.97 / 91.97 | 87.51 / 87.53 | 0 / 0 | 1 / 1 |
| Splicing connectors | 29.81 / 31.27 | 16.91 / 16.85 | 50 / 51 | 1 / 1 |
| All five | 65.95 / 66.11 | 49.93 / 49.71 | 144 / 146 | 16 / 17 |

The final row pools pixels for logical Dice and gives each defective photo equal weight for the mean. The spatial baseline had 338 / 341 complete logical misses and 26 / 26 false alarms. Pooled combined Dice rose from 33.44% / 34.71% to 62.62% / 63.03%. Pooled structural Dice rose from 19.06% / 21.29% to 24.50% / 26.94%, while complete physical misses increased from 336 / 334 to 359 / 357. The earlier main inspector remains stronger.

The same procedure runs on every normal collection. It still uses manually designed routing criteria, assumptions about compact and elongated parts, and geometric rules for missing objects. These results concern this development benchmark. Generalization and a unified learned decision mechanism remain open.

## Running the inspector

Use BGR images resized to a 640-pixel long edge with `normal_parts.data.read`. Train the shared spatial networks once. Fit a separate normal reference for each collection. The inspector receives images without product names.

```python
from normal_parts.site_route import Inspector, Shared, bank

shared = Shared.learn([bank(images) for images in training_sets], seed=42)
inspector = Inspector.learn(shared, train_images, validation_images, seed=42)
masks = list(inspector.inspect(test_images))
```

The mobile replay combines previously stored per-photo results. The live checks fit the networks from images and compare counts only after inference. The frame check separately verifies the underlying count masks against the original occupancy experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.mobile_set_replay
python -m normal_parts.site_frame_check "${roots[@]}"
python -m normal_parts.site_route_results
python -m normal_parts.site_route_check 42 "${roots[@]}"
python -m normal_parts.site_route_check 7 "${roots[@]}"
```

For this checkpoint the initial separate mobile training job ended before writing its archive. We reconstructed the mobile comparison from the independently fitted component measurements. The two live five-product runs before the boundary addition then matched all per-photo counts, including the reconstructed mobile results. After adding boundaries we retrained the changed branch through the inspector and verified all 310 tray photos in each run. The totals above combine that updated branch with the unchanged four products. The live commands shown here include the new branch. Count equality checks annotation size, overlap and predicted area, without claiming bitwise mask identity.
