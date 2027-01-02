# Where is the gap in a damaged part?

The [previous experiment](SHARED_DENSE_TINT.md) sometimes highlighted an entire part when only a slice of its rim was missing. It also missed small gaps. We tested a more local question. If we walk around a part, where does the bright rim disappear?

This is a separate screw bag experiment on the mobile inventory branch. The [five-product inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) stays unchanged.

## Learning from intact parts

1. Refit the part locator on the first 96 sorted healthy training photos. Sample brightness outward from each predicted center in 128 directions. The middle of the typical bright band tells us roughly where to look for metal.
2. Dim random wedges toward the brightness of the center. Leave a quarter of each batch intact. Train a small network to recognize the altered directions. The last direction neighbors the first, just as on a clock.
3. Compare the strongest three-direction average with the maximum on the 96 training and 60 healthy validation photos. A missing part can leave an empty patch that resembles a huge gap. Shadows on intact parts also fooled the network. Accept only positive part scores below the healthy median. Draw the predicted gap across the learned band with half a grid step of leeway.
4. Check whether the opening is unusually bright or uneven using its mean plus standard deviation. If that exceeds the healthy maximum, mark the center instead. This takes precedence because a blocked center can confuse the rim network.

## Results on the same 341 bags

Each pair shows seeds 42 and 7. A hit means at least one highlighted pixel overlaps the damage. Mean Dice gives each damaged photo equal weight.

| Check | Hits out of 82 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 62 / 61 | 56.089 / 55.100% | 73.635 / 71.018% |
| Rim only | 64 / 63 | 59.109 / 58.243% | 74.422 / 73.423% |
| Opening only | 62 / 61 | 57.030 / 56.141% | 74.195 / 71.556% |
| Both | 65 / 64 | 61.143 / 60.278% | 75.078 / 74.091% |

Both runs recovered gaps on bags 023, 029 and 033. The opening check changed 071 and 074. It prevented a lost hit when the rim network ran alone. No logical or healthy prediction changed. Healthy alarms stayed at 1 / 2 of 122.

This study used benchmark failures to choose the checks. The circular view and confidence rule are hand-designed. Replacing an entire warning can erase unrelated damage. The experiment still misses 17 / 18 damaged bags and falls short of 85% structural Dice. The two seeds share the same test photos.

## Reproduce the [report](shared_dense_sector.txt)

Run from the repository root with the vision dependencies installed. Supply the extracted product folder and both saved predictions.

```sh
python -m normal_parts.shared_dense_sector_report .artifacts/cross/screw_bag \
  42 shared_dense_tint_42.txt.xz 7 shared_dense_tint_7.txt.xz
python -m unittest tests.test_shared_dense_sector
```
