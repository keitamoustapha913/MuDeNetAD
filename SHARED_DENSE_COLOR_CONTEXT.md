# Which part of a warning belongs to the defect?

The [stand-alone inventory experiment](SHARED_DENSE_CONFLICT.md) found an unusual washer in bag 072. It also marked a normal screw. That one photo contributed the largest number of wrongly highlighted or missed pixels in run 42 and the second largest in run 7. We investigated why both parts attracted warnings.

## Learn color in context

The [local model](normal_parts/shared_dense_color_context.py) looks at 21-pixel square neighborhoods. It measures average brightness, brightness variation and two color differences. During training we randomly shift the color differences while keeping the brightness measurements fixed. A small neural network learns to distinguish those altered examples from real neighborhoods in the first 96 healthy training photos. We use the highest sampled score on healthy validation images as the threshold.

We compared four ways of handling a warning split into several pieces.

1. **Peak** keeps the pieces containing a score above the healthy threshold. If none qualify we keep the original warning.
2. **Nearby** also keeps pieces within one neighborhood width of a qualifying piece. This preserves the second part of a stain on bag 056.
3. **Protected** keeps the original prediction if two substantial pieces have similar bounding boxes. This protects repeated items but also preserves unrelated fragments with similar box dimensions.
4. **Shape** checks whether the outlines themselves repeat. We align the centers of the cropped masks, turn tall crops sideways and measure intersection over union. Two pieces of at least 21 pixels with overlap of at least 50% preserve the whole prediction.

## Check all five products

We applied the same local procedure separately to each collection in the [frozen five-product archive](shared_palette_prior.txt.xz). The archive predates several improvements to the main inspector, particularly for breakfast boxes and connectors. These are paired comparisons on that snapshot. Each pair shows seeds 42 / 7.

| Product | Original pooled structural Dice | After shape check | Changed photos |
|---|---:|---:|---:|
| Juice bottle | 86.685 / 86.496% | 86.743 / 86.553% | 1 / 1 |
| Breakfast box | 89.113 / 88.998% | 89.113 / 88.998% | 0 / 0 |
| Screw bag | 85.724 / 85.850% | 85.879 / 86.004% | 1 / 1 |
| Pushpins | 85.065 / 85.272% | 85.065 / 85.284% | 0 / 1 |
| Splicing connectors | 88.341 / 88.528% | 88.341 / 88.528% | 0 / 0 |

The [full comparison](shared_dense_color_transfer.txt) shows why the repeated shapes matter. With only the nearby check, run 7 pushpin logical Dice fell from 86.828% to 84.093%. Wire ends also disappeared from six damaged connector photos per run. Checking for repeated outlines preserved those predictions. The shape option changed no logical or healthy masks on the five collections.

## Compare parts within a bag

The local model still failed to separate the washer and the screw. A second [inventory experiment](normal_parts/shared_dense_color_pairs.py) used the neural detector of recurring parts. It found four compact parts per healthy bag. We measured the largest color difference between parts in the same picture over 96 training and 60 validation pictures. The largest differences were 24.58 / 24.91. The two warnings on bag 072 differed by 26.22.

For exactly two warning regions of at least 21 × 21 pixels in area, we compare their average colors in 42-pixel square windows centered on each region. If the difference exceeds the healthy maximum, we discard the region closer to the median training part color. Ties leave both regions intact. This assumes one of the two regions is normal. It can fail when both are defective. This second check was evaluated only on the experimental inventory route.

## Results on the stand-alone inventory route

The [local comparison](shared_dense_color_context.txt) and [paired comparison](shared_dense_color_pairs.txt) use the same frozen inputs. The shape check improved bag 056, the pair check improved bag 072 and no other prediction changed. An independent recount using cached part centers confirmed the following results.

| Structural measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous pooled Dice | 82.261% | 81.901% |
| Shape alone | 82.407% | 82.046% |
| Pair alone | 82.868% | 82.506% |
| Both | 83.016% | 82.653% |
| Mean Dice per damaged photo, before → after | 71.248 → 72.109% | 70.384 → 71.248% |
| Incorrect pixels removed | 2,663 | 2,677 |
| Correct pixels removed | 0 | 0 |
| Damage hits out of 82 | 75 | 74 |

Bag 056 retained 447 correct pixels in both runs. Bag 072 retained 911 / 918. Both runs still flagged zero of 122 healthy bags and overlapped 134 of 137 logical defects. Logical Dice stayed at 95.602 / 95.490%. Combined Dice reached 95.347 / 95.229%.

The 85% structural target remains unmet on this route. The new checks can only remove predictions, so they cannot recover the seven or eight complete misses. The rules for grouping fragments, comparing shapes and choosing a pair are hand designed. Test failures informed development. The main inspector is unchanged and generalization needs a blind test.

## Reproduce

Run in Bash with the project environment active. The first command uses the older five-product predictions. The other commands use the independent inventory experiment.

```bash
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.shared_dense_color_context shared_palette_prior.txt.xz "${roots[@]}"
for seed in 42 7; do
  python -m normal_parts.shared_dense_color_context "shared_dense_conflict_${seed}.txt.xz" "${roots[2]}"
done
python -m normal_parts.shared_dense_color_pairs "${roots[2]}" \
  42 shared_dense_conflict_42.txt.xz 7 shared_dense_conflict_7.txt.xz
python -m unittest tests.test_shared_dense_color_context tests.test_shared_dense_color_pairs
```

To regenerate the two inventory archives in an empty directory, insert `--save-to DIRECTORY` before the first seed in the [inventory review command](SHARED_DENSE_CONFLICT.md#reproduce). Both regenerated archives matched the independently replayed masks byte for byte.
