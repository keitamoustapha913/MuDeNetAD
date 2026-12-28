# Learning what shows through a torn enclosure

The [previous standalone detector](SITE_VISIBLE_LINK.md) highlighted 202,353 extra pixels on healthy and physically damaged screw bags in the first run. It missed 122,068 damaged pixels. Several torn bags had no warning at all. The openings exposed the same dark surface visible around healthy bags.

## Learning without examples of damage

Use the existing inventory and enclosure discovery stage to estimate the frame and the radius of a recurring compact object. Sample pixels outside the frame and well inside it from every fourth healthy training photo. These locations supply labels for a small neural network. It uses local color, brightness and contrast to distinguish the exterior from the contents. No product name or fixed corner coordinates enter the network.

The first version also marked background around normal folds. We now estimate the outline by closing gaps in the predicted interior. A region inside this outline must have more than a quarter of its pixels confidently resembling the exterior at least one learned radius inside. The confidence cutoff comes from the current exterior. The minimum core area is the larger of the squared radius and the largest qualifying core on healthy validation images. Add qualifying regions to the earlier mask.

## Screw-bag replay

Each pair gives seeds 42 and 7. Structural Dice includes false positives on healthy photos.

| Gap closing radius | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 |
|---|---:|---:|---:|
| Previous | 13.82 / 13.34 | 16.55 / 17.95 | 47 / 46 |
| 4 object radii | 15.67 / 14.98 | 20.71 / 22.16 | 41 / 40 |
| 6 object radii | 16.00 / 15.28 | 21.25 / 22.72 | 40 / 39 |
| 9 object radii | 16.22 / 15.47 | 21.50 / 22.97 | 40 / 39 |
| 12 object radii | 16.28 / 15.53 | 21.56 / 23.03 | 40 / 39 |

Both runs recovered overlap on structural examples 000, 001, 002, 004, 006, 010 and 013. No other predictions changed. Logical Dice stayed at 93.32% and 93.09%. Combined Dice rose to 91.48% and 91.07%.

The scale comparison was retrospective. Closing gaps and applying density thresholds remain engineered decisions. Dark contents could resemble the background. The largest unresolved errors include foreign objects and excessive highlighting away from the defect. This check alone cannot resolve them.

We checked incoming counts for all 341 bags in both runs. Refitting the exterior network reproduced the union masks pixel for pixel on all 682 comparisons. Other collections use archived counts. Across five products, pooled structural Dice reached 76.12% and 74.95%. Complete physical misses fell to 175 and 177 of 432. These results still require a blind evaluation.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --exterior
python -m unittest tests.test_site_exterior
```
