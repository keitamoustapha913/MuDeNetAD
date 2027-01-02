# How many long parts belong in a bag?

The [experimental inspector](SHARED_DENSE_CUTOUT.md) missed 86 / 87 of 137 logical screw bag defects. Ten misses per run had annotations covering over 130,000 pixels each. The model knew how many compact objects to expect, but could accept a bag with a missing screw or two screws of the same length.

**The new inventory check recovered 46 / 53 logical misses without adding healthy alarms.** A separate problem remains. Some damaged components resemble extra parts and lead to overly broad outlines. The main inspector stays unchanged.

## Learn from the clearest photos

1. Refit the earlier compact inventory on the first 96 healthy training photos of each product. Only screw bags qualified in both runs. At half resolution, subtract the average healthy appearance, threshold with Otsu's method inside the learned enclosure, and cover the strongest compact matches.
2. Use the [elongated region proposals](SHARED_MOBILE_LENGTHS.md) to estimate the lengths of remaining bright objects. Consider the most frequent lengths first, suppress nearby peaks and count matches near each candidate in each photo. Accept a positive quantity only when that quantity recurs in a strict majority of training photos. Both runs found **one 57-pixel part and one 83-pixel part**. The downstream comparison is explicitly limited to two distinct sizes with one of each. Other inventories are skipped.
3. Align the clearer examples by comparing each crop with its reversal. Match the more distinctive ends to separate brightness peaks. Both runs found 78 complete sets. These automatically generated labels can be wrong.
4. Refit the [endpoint classifier](SHARED_MOBILE_EXTRA.md) on those sets. Train a second convolutional network on strips extending from each peak. It learns both whether the proposed direction follows a part and which length the part resembles. Training negatives include wrong directions and unrelated peaks. At inspection time compare 72 directions for each of the three most likely ends.
5. Learn the normal amount of remaining material from brightness, contrast and fine texture using the [remainder model](SHARED_MOBILE_REMAINDER.md). A missing end alone is ambiguous. A weak second end **and** unusually little remaining material support a shortage. Both measurements must fall below their respective minima on training and healthy validation photos.

For a shortage, the model outlines available space inside the enclosure. A third strong end with three plausible directions indicates a possible extra part. The inspector outlines all candidates of the repeated length. If the two best parts strongly favor the same length, it marks the difference at both tips. The weakest of the two length preferences must exceed every healthy conflict. Extra and length warnings apply only to empty prior predictions. A shortage can replace an earlier warning.

## Comparison

Numbers are paired by seed, 42 then 7. Both runs use the same 341 bags. See the [first report](shared_dense_spans_42.txt) and [second report](shared_dense_spans_7.txt) for every comparison. The first six checks each start from the earlier segmentation predictions. The joint check combines the guarded quantity and length decisions.

| Check | Logical hits / 137 | Mean logical Dice per photo | Pooled logical Dice | Pooled structural Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 51 / 50 | 32.877 / 32.850% | 80.192 / 80.043% | 39.240 / 27.412% | 79.475 / 78.756% |
| Shortage by end count | 63 / 62 | 41.443 / 41.388% | 92.438 / 92.247% | 8.775 / 8.121% | 86.669 / 85.992% |
| Shortage by material | 65 / 64 | 40.113 / 40.057% | 86.882 / 86.706% | 39.240 / 27.412% | 86.179 / 85.481% |
| Require both | 59 / 58 | 39.970 / 39.914% | 92.186 / 91.987% | 39.240 / 27.412% | 91.355 / 90.569% |
| Require both and check extras | 69 / 69 | 45.740 / 46.325% | 92.591 / 92.448% | 38.314 / 27.128% | 91.706 / 90.955% |
| Length conflicts alone | 81 / 89 | 47.658 / 50.377% | 80.589 / 80.497% | 39.240 / 26.960% | 79.869 / 79.177% |
| Joint | 97 / 103 | 60.510 / 63.335% | 92.897 / 92.759% | 38.314 / 26.912% | 92.011 / 91.251% |

All checks raised zero / two alarms on 122 healthy test bags. The joint check found part of 36 / 34 physical defects out of 82. Pooled scores favor large missing-item annotations. The inspector still misses many individual defects. Candidate filters, the two-size eligibility rule, angle spacing and rectangle widths are engineered choices. Test errors informed development, so this is a retrospective benchmark.

## Reproduce

Run the [report](normal_parts/shared_dense_spans_report.py) for each seed. It refits the earlier models from the photographs.

```bash
for seed in 42 7
do
  python -m normal_parts.shared_dense_spans_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
python -m unittest tests.test_shared_dense_spans
```
