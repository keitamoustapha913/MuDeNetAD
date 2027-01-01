# Distinguishing a local break from an inventory shortage

The [single-image inspector](MOVING_INSPECTOR.md) highlighted 419,098 pixels on three damaged bags with just 2,053 annotated pixels between them. The original search put the damaged part below the four selected matches on photos 032 and 041. A missing component warning could therefore cover most of a bag even when the component was still there.

## Two predictions from healthy crops

A [center network](normal_parts/mobile_parts.py) learns the strongest four recurring positions from normal training photographs and searches the whole image again. We kept the earlier [presence experiment](MOTIF_PRESENCE.md) setting without artificial rectangles. A separate network learns to reconstruct a map of erased material. It sees 24 by 24 crops with random smooth regions replaced by noisy background color. A quarter remain intact. The targets cover only the hidden portion of the bright material in the median crop. Unlike the [earlier straight cut experiment](MOVING_REPAIR.md), the synthetic boundary can curve and the candidate centers come from a second search.

The strongest spare center on healthy validation images sets the minimum response. A repair also requires more predicted missing material than on any validation crop. Among eligible candidates we choose the largest predicted loss. The first version flagged healthy bag 024 at both seeds and replaced a correct broad warning on logical bag 133 at seed 7. We then required the candidate response to fall below the weakest required center in validation. This additional check was chosen after examining benchmark failures.

## Effect of replacing existing predictions

The pairs show seeds 42 and 7 on the same 341 screw bags. The audit replays [direct inspector counts](moving_inspector_results.txt) on unchanged images. Only the review networks are freshly trained here.

| Check | Structural pooled Dice | Mean structural Dice per photo | Physical photos touched out of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| Original | 0.89 / 0.89% | 0.56 / 0.56% | 4 / 4 | 0 / 0 |
| Erased area alone | 5.65 / 6.08% | 9.29 / 9.66% | 14 / 13 | 1 / 1 |
| Confirmed, whole component | 6.92 / 7.03% | 7.02 / 7.10% | 13 / 12 | 0 / 0 |
| Confirmed, erased area | 5.13 / 5.55% | 8.12 / 8.48% | 12 / 11 | 0 / 0 |

Confirmed erased areas reduced highlighted pixels on damaged photos from 422,458 to 8,234 and 8,156. Both runs retained 83.90% logical Dice and reached 82.94% combined Dice. The narrower estimate scored better per damaged photo, while full components had higher pooled structural Dice. Photo 074 lost its small initial overlap. The improvement remains far below the 85% structural target. This review addresses missing material on recurring parts. Large defects elsewhere in the image remain a priority. The five-product hybrid inspector is unchanged.

## Reproduce

Use the environment in [the setup guide](LIVE_INVENTORY.md). The audit prints seed, replacement policy, mask choice, logical and physical overlap counts, healthy alarms, predicted physical pixels, pooled logical Dice, pooled and mean structural Dice and pooled combined Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_erasure_check .artifacts/cross/screw_bag | cmp - moving_erasure_results.txt
python -B -m moving_erasure_audit
python -B -m unittest tests.test_moving_erasure tests.test_moving_inspector
```

## Applying the review to one photo

With the training and validation arrays and the fitted inspector from [the previous example](MOVING_INSPECTOR.md), fit the review once. Pass the same seed to both fits. The default chooses the narrower outline for its higher average overlap per damaged photo. Set `whole=True` to compare the whole component.

```python
from moving_erasure import Review
from moving_inspector import collect

train = load_normals(root / "train/good")
valid = load_normals(root / "validation/good")
search = inspector.space.search
points, bank = collect(train, search)
review = Review(train, valid, search, points, bank, seed=42)
image = read(root / "test/good/000.png")
mask = review.refine(image, inspector.predict(image))
```
