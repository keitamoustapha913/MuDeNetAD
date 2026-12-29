# Where should a missing divider have been?

The [stable cell detector](SITE_STABLE_CELLS.md) discovered 15 compartments and 22 internal boundaries in healthy pushpin trays. It located the missing dividers but drew each as a two-pixel strip on a 96 by 96 grid. Small shifts in tray position can move most of a thin divider outside that strip. Logical photo 069 scored 39.57% Dice.

## Learning the position from the rest of the tray

The [reconstruction network](normal_parts/site_divider_context.py) uses the discovered layout to extract a 33-pixel-wide strip around each boundary in the 640 by 376 image. It divides each strip into four sections. Within each section it takes the median profile across the strip using the minimum color channel to suppress yellow pins. Each profile is scaled to its own brightness range.

We randomly hide boundaries on 372 healthy training images and train a network with 64 hidden units to reconstruct the missing profiles from the visible ones. Loss is measured only at hidden boundaries. At evaluation the upstream detector identifies missing dividers. We hide their profiles, interpolate each prediction along the divider and outline values above 40% of the local peak. We only review pure divider masks whose resized area still matches the incoming prediction. Area equality cannot guarantee identical outlines.

## Did the network use the other dividers?

On 69 healthy validation trays we hid each of the 22 boundaries individually. We compared the prediction with the observed profile. The shifted control gives each tray the prediction made from the preceding tray, wrapping around at the start. Lower mean squared error is better.

| Profile source | Seed 42 | Seed 7 |
|---|---:|---:|
| Median healthy training profile | 0.05408 | 0.05408 |
| Context from another tray | 0.10160 | 0.09827 |
| Context from the same tray | **0.02098** | **0.01780** |

## Localization results

| Measure | Coarse strip | Median profile | Neural reconstruction |
|---|---:|---:|---:|
| Mean Dice on 13 divider photos | 68.23% | 69.84% | 83.85 / 82.76% |
| Mean logical Dice on all 91 defective trays with logical errors | 84.78% | 85.01% | 87.01 / 86.85% |
| Pooled logical Dice on trays | 91.818 / 91.814% | 91.890 / 91.886% | 91.984 / 91.973% |

All 13 divider photos improved at each seed, including photo 069 at 80.5% and 82.3%. No healthy or structural predictions changed. The five-product replay reused earlier layouts and predictions, refit the network and checked class order, truth areas and overlap bounds for all 1,568 photographs per seed. All 15 pooled targets still passed. Only pushpins supplied a stable layout.

## Rotation check

We rotated all tray photos clockwise by 90 degrees, repeated discovery and training, and rotated the predicted masks back. Both runs rediscovered 15 compartments. The standalone divider detector covered all 13 known divider cases with mean Dice of 81.94% and 83.44%. It also raised warnings on two other logical photos in both runs and one healthy tray in the second. This diagnostic bypasses the rest of the pipeline. It tests a new orientation of familiar images. It cannot establish transfer to another product.

This retrospective experiment still relies on engineered grid discovery, brightness profiles, the upstream alarm and an outline threshold. No defect annotations were used in training.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order. The standalone diagnostic prints all divider warnings, including those outside the 13 divider photos (logical IDs 062–069 and 076–080).

```bash
python -m normal_parts.site_set_route "${roots[@]}" --divider-context
python -m normal_parts.site_divider_context_check "${roots[4]}"
python -m normal_parts.site_divider_context_check "${roots[4]}" --rotate
python -m unittest discover -s tests -p test_site_divider_context.py
```
