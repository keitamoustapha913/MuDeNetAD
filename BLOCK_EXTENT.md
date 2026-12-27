# How much of a changed part should the network highlight?

The [group prediction study](BLOCK_PREDICT.md) found that on a typical connector the outline covered an area less than a third the size of the annotation. The largest score often lies on the most conspicuous detail of a changed part. A threshold relative to that score may discard the rest of the part.

## Comparison

We keep the earlier combined image alarm fixed for each seed. It compares normal-calibrated inventory and average network scores and raises a warning if the stronger standardized signal exceeds its validation maximum. Every method sees the same admitted photos. For each photo, the earlier model supplies four grids of prediction errors. The grids describe deviations from normal position, fixed neighborhoods, shuffled groups and groups learned from normal variation.

- **Original** interpolates the network's softplus scores and selects pixels above half the grid maximum.
- **Wider** uses one quarter of that maximum.
- **Sigmoid** converts the same logits to bounded scores before interpolation, again using half the maximum. These scores come from weighted training and need not be calibrated probabilities.
- **Rectangle** retrains the decoder with the four grids and copies normalized by their individual maxima. We combine binary cross entropy with a soft Dice loss that gives every example equal weight. The network predicts sigmoid scores using the original rectangular edits.
- **Region** uses the same decoder and loss with simulated changes that follow the material visible in each good photo. Starting at a random cell, a region grows along paths that cost more when neighboring cells look different. We copy measurements from a shifted location into that region. Its area varies from three cells to a third of the grid. This also changes the size distribution, so the comparison cannot isolate shape alone.
- **Held out** trains the region decoder on the other four products. The target still supplies normal references, and the shared original alarm uses all five products. Only the new outline network is held out.

Training uses good photos and synthetic edits. The trial is retrospective because benchmark failures motivated it. The same procedure runs on every product without named components or supplied product coordinates.

## Results on real products

The original counts matched both archived runs on all 1,568 photographs. Pooled scores combine pixels across all products, including healthy photos. Mean logical Dice gives each logical photo equal weight within a product, then weights the five products equally. Pairs show seeds 42 and 7. These are experimental model scores, separate from the main inspector.

| Outline | Logical pooled | Logical mean | Structural pooled | Combined pooled | Marked pixels on healthy photos |
|---|---:|---:|---:|---:|---:|
| Original | 24.54 / 24.02 | 17.42 / 17.77 | 17.20 / 18.46 | 23.77 / 23.47 | 224,954 / 196,168 |
| Wider | 34.09 / 34.52 | 21.30 / 21.82 | 12.12 / 15.98 | 30.34 / 31.60 | 1,056,646 / 787,990 |
| Sigmoid | 35.61 / 35.14 | 19.28 / 18.72 | 12.63 / 17.72 | 31.95 / 32.81 | 1,063,345 / 681,738 |
| Rectangle | 31.63 / 33.69 | 19.98 / 20.82 | 19.27 / 26.82 | 30.30 / 33.12 | 373,390 / 253,651 |
| Region | 34.62 / 36.27 | 20.72 / 21.34 | 18.90 / 23.54 | 32.84 / 34.93 | 446,993 / 437,734 |
| Held out | 32.46 / 34.30 | 19.67 / 19.82 | 20.27 / 25.54 | 31.26 / 33.52 | 327,391 / 337,048 |

Training with irregular regions improved pooled logical Dice over rectangles by 2.99 and 2.58 percentage points. Simply lowering the old cutoff still yielded slightly higher mean logical Dice than region training. That wider control also marked much more healthy area and reduced structural Dice. Every method flagged the same 32 and 30 healthy photos.

The region decoder recovered three complete logical misses per run. It left 341 and 340 of 561 logical defects without overlap. On bottles mean logical Dice went from 29.73 / 33.05 to 39.69 / 42.72. On connectors it rose from 12.22 / 12.58 to 16.66 / 17.08. On screw bags it remained below 0.1% in both runs. Improving area alone cannot rescue a rejected image or identify which freely moving object violates an inventory.

## Reproduction

Set the Bash array `roots` to the five dataset directories. The first command fits the networks and records intersections and areas. The second uses the earlier alarm scores to replay every comparison.

```bash
python -m normal_parts.block_extent_check "${roots[@]}"
python -m normal_parts.block_extent_results
```

## Subtle changes and false alarms

The region model still marked about twice the original number of pixels on healthy products. We repeated training with the same region masks while mixing 10% to 100% of the donor measurements into each edited photo. The mixing fraction is sampled independently for each training image. The goal was to identify small deviations in normal-looking components.

With the original alarm, mild changes made the outlines broader. Healthy pixel counts rose to 814,059 / 698,797. Dividing the original region score by its average at the same position in healthy validation photos plus 0.05 reduced healthy pixel counts to 279,397 / 270,813, but pooled logical Dice dropped to 19.52 / 19.69. Neither correction worked well for outlining.

We next let the new networks supply the spatial alarm signal. The inventory measurement and calibration procedure stayed fixed. The table compares using the same network for both tasks with separating them.

| Alarm and outline | Pooled logical Dice | Mean logical Dice | Pooled structural Dice | Pooled combined Dice | Logical misses | Healthy alarms | Healthy pixels |
|---|---:|---:|---:|---:|---:|---:|---:|
| Region for both | 34.83 / 36.00 | 19.97 / 19.93 | 18.70 / 20.58 | 32.91 / 34.24 | 348 / 351 | 27 / 25 | 388,912 / 332,855 |
| Mild for both | 36.02 / 36.48 | 20.50 / 20.12 | 15.88 / 19.09 | 32.98 / 34.22 | 338 / 341 | 26 / 26 | 678,865 / 553,245 |
| Mild alarm, region outline | 35.42 / 36.44 | 20.91 / 20.78 | 19.06 / 21.29 | 33.44 / 34.71 | 338 / 341 | 26 / 26 | 357,909 / 347,279 |

Compared with using the region model for both decisions, the mild alarm recovered a net ten logical photos in each run. Compared with using the mild model for both, the region outline marked fewer healthy pixels and improved combined Dice in each run. The split was chosen after reviewing these benchmark comparisons. Using the mild model alone still gave slightly higher pooled logical Dice.

## Running the two networks from normal examples

The [experimental inspector](normal_parts/block_inspect.py) shares two convolutional networks across all five products. A normal reference set is still needed for each product. The example uses lists of BGR images resized to a 640-pixel long edge, as returned by `normal_parts.data.read`. Each training bank needs more than 160 photos. The earlier photos fit the reference model, the next 64 estimate normal errors, and the final 96 supply training edits.

```python
import numpy as np
from normal_parts.block_inspect import Shared, Reference
from normal_parts.grid_context import describe

def grid_bank(photos):
    return np.stack([describe(image) for image in photos])

banks = [grid_bank(photos) for photos in training_sets]
model = Shared.learn(banks, seed=42)
ref = Reference.learn(banks[0], grid_bank(validation_sets[0]))
masks = list(ref.inspect(model, new_photos))
```

The check below trains from scratch and generates masks before loading the archived evaluation counts. It checks annotation, intersection and predicted area per photograph. Equal counts cannot establish bitwise equality of the masks.

```bash
python -m normal_parts.block_blend "${roots[@]}"
python -m normal_parts.block_blend_results
python -m normal_parts.block_inspect_check "${roots[@]}"
```

The live rerun matched all 3,136 sets of per-image counts across both seeds. The following table reports the split model only.

| Product | Pooled logical Dice | Mean logical Dice | Logical misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Breakfast box | 56.54 / 56.71 | 37.92 / 37.56 | 33 / 33 | 4 / 4 |
| Juice bottle | 57.37 / 57.44 | 43.43 / 42.13 | 53 / 56 | 1 / 1 |
| Pushpins | 20.27 / 26.98 | 6.08 / 6.99 | 70 / 70 | 19 / 19 |
| Screw bag | 0.25 / 0.57 | 0.20 / 0.35 | 132 / 131 | 1 / 1 |
| Splicing connectors | 29.81 / 31.27 | 16.91 / 16.85 | 50 / 51 | 1 / 1 |

Pushpins account for 19 of 26 healthy alarms. Screw bags account for 132 / 131 logical misses. The next comparison should isolate count and identity errors in moving parts. A decoder trained on spatial replacements cannot be assumed to recognize that one extra familiar part has replaced another.
