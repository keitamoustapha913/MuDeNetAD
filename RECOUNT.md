# Four familiar parts can still make an incorrect inventory

The [previous detector](FAMILIAR.md) missed nine and eleven logical defects on 137 anomalous bags. Some missed bags contained four compact parts, just like a good bag. A type was missing and another type appeared too often. Counting the total could never detect the substitution.

## Reusing a learned inventory

The moving pattern search discovered four recurring parts on normal bags. Only screw bags passed this discovery stage in the [five-product comparison](MOTIF_SPACE.md). We reuse the normal appearance model from [compact part inspection](MOTIF_DAMAGE.md). The system samples brightness around each centre at several distances. CountNet learns a grouping that rewards confident assignments, distinct types and stable totals across good photos. Both training seeds found two types with two examples of each. Each reproduced the expected mix in 59 of 60 good validation images. The grouping can still be wrong.

Earlier inventory checks could leave a prediction empty if the appearance classifier was uncertain. We now ask whether every detected part resembles some good training example. The weakest required match must be at least as strong as on the weakest good validation photo. The spare match must stay below or equal to its validation maximum. We compare each part with its nearest training profile and require all distances to stay within the maximum on validation photos.

Only an empty prediction can change. If the learned type counts disagree and the checks pass, we highlight the estimated free space in the learned enclosure. The missing part could have occupied many positions. This is a broad warning about a shortage, so it can have a large influence on pooled Dice.

## Why check appearance?

On damaged bag 033 a 204-pixel defect confused the classifier. Using counts alone generated a 139,039-pixel warning. The largest nearest-profile distance was 70.21, above the 68.51 validation maximum. The appearance check stopped the warning. It still missed the damage.

| Screw-bag comparison, seeds 42 / 7 | Logical Dice | Structural Dice | Mean logical Dice per photo |
|---|---:|---:|---:|
| Previous | 88.70% / 89.63% | 85.95% / 85.27% | 77.80% / 77.23% |
| Counts only | 91.75% / 91.63% | 58.29% / 58.09% | 79.86% / 78.60% |
| Also check required and spare responses | 91.75% / 91.63% | 58.29% / 58.09% | 79.86% / 78.60% |
| Also check familiar appearance | 91.75% / 91.63% | 85.95% / 85.27% | 79.86% / 78.60% |
| Same checks, full enclosure | 91.80% / 91.65% | 85.95% / 85.27% | 79.87% / 78.61% |

We kept the existing free-space estimate for consistency with previous shortage predictions. The full enclosure scored slightly higher but includes visible parts. Both seeds recovered logical bags 119 and 127. Seed 42 also recovered 121, already detected at seed 7. No physical or good prediction changed. All 15 pooled targets passed at each seed. The distance margin on the damaged bag is small. This is retrospective evidence on a benchmark that guided development.

## Reproduction

Run in the vision environment. The replay verifies the eligible collections against the earlier mobile model and checks photo coverage and pixel counts. Omit the output directory from the results command to read the saved archive.

```bash
out=$(mktemp -d)
for seed in 42 7
do
  python -m normal_parts.recount_check .artifacts/cross/screw_bag "$out" "$seed"
done
python -m normal_parts.recount_results "$out"
python -m unittest tests.test_recount tests.test_motif_damage
```
