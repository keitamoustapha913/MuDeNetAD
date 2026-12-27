# Checking broad warnings against learned composition

Three good breakfast boxes accounted for 97,576 falsely marked pixels at seed 42 after the [support experiment](SITE_SUPPORT.md). In these boxes fruit placement varied while the overall contents remained familiar. A different failure occurred on logical photo 005. The earlier warning covered only 3,108 of 46,250 marked pixels even though the [presence network](SITE_PRESENCE.md) had identified the affected compartment. That prediction was normally used only on an empty mask.

## What stays consistent when pieces move?

Imagine putting a piece of fruit on one side of a compartment. That leaves less space for fruit on the other side. The two sides can vary more than the total. We look for visual properties with this behavior using good training images.

Use the existing normal-only spatial route with a single appearance group. Only breakfast boxes qualified. For each region shared by two patch-location networks, convert each standardized color and texture vector into 128 random cosine features. Split the region in half along twelve directions. Estimate the covariance of the intact average and the sum of the two halves' covariances. The latter describes how much the total would vary if the sides were independent.

Solve a regularized generalized eigenvalue problem to find eight combinations of features with large independent variation relative to intact variation. On good validation photos, retain combinations whose variance ratio is at least two. A deviation from the median beyond the largest validation deviation at either start protects the warning. If no combination qualifies, leave the original decision alone. A synthetic test reverses a relationship between two halves while preserving their marginal distributions. Both starts detect the change. This is evidence of sensitivity to a relationship and does not establish that the model counted individual objects.

## When to change the outline

Only review masks at least as large as the smallest discovered region. Keep the existing prediction if the learned relationship flags the photo or the [local patch score](SITE_OUTLIER.md) exceeds its normal maximum. Otherwise compare the two neural presence scores for a shortage.

- If both are at most 1.5, clear the warning.
- If both exceed four, use the presence network's predicted region.
- In between, leave the original mask alone.

These decisions use only normal-relative scores and predicted area. The choice of checks and thresholds was informed by benchmark failures.

## What changed on breakfast boxes?

Pairs give runs 42 and 7. Both use the same two relationship and presence fits. Local scores and prior masks depend on the run.

| Checks before clearing a warning | Logical Dice (%) | Structural Dice (%) | Logical misses of 83 | Physical misses of 90 | Good alarms of 102 |
|---|---:|---:|---:|---:|---:|
| Previous detector | 85.44 / 84.65 | 80.73 / 78.58 | 2 / 1 | 44 / 40 | 5 / 7 |
| Relationship and local | 82.82 / 82.15 | 84.15 / 81.81 | 13 / 12 | 44 / 40 | 2 / 4 |
| Presence and local | 83.33 / 82.54 | 83.48 / 81.18 | 5 / 4 | 44 / 40 | 2 / 4 |
| Relationship and presence | 86.29 / 85.48 | 80.74 / 78.47 | 3 / 2 | 45 / 41 | 2 / 4 |
| All three, clear only | 86.33 / 85.53 | 83.48 / 81.18 | 2 / 1 | 44 / 40 | 2 / 4 |
| All three, also use strong shortage outlines | 86.96 / 86.28 | 83.48 / 81.18 | 2 / 1 | 44 / 40 | 2 / 4 |

Both runs cleared good photos 013, 015 and 045. Logical photo 005 now covers 36,944 true pixels. Photo 011 lost some coverage, from 36,033 to 33,337 true pixels. The structural Dice gain comes entirely from avoiding false alarms on good photos. Mean structural Dice on damaged boxes stayed at 34.49% / 38.39%.

Across all five products the experimental detector reached 86.33% / 86.12% logical, 75.58% / 74.30% structural and 85.37% / 85.19% combined Dice. Good alarms fell from 24 / 28 to 21 / 25 out of 575. The five structural targets remain unmet. An independent evaluation is still needed.

## Reproduction

The first command takes the five data directories in a shell array named roots. The second can replay the archived measurements directly.

```bash
python -m normal_parts.site_confirm_check "${roots[@]}"
python -m normal_parts.site_confirm_results
python -m unittest tests.test_site_confirm
```

Fresh fits at both seeds matched the replay on all 275 breakfast-box photos. The check used placeholders of the previous predicted areas and recounted overlap and area for each changed output. It did not retrain the full earlier pipeline.
