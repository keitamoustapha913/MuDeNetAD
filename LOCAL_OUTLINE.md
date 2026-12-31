# Finding a smaller outline within a suspected defect

The [neural voting study](PROFILE_VOTE.md) highlighted broad areas around two physical defects the main inspector missed. We tested whether normal photographs could tell us which pixels were most unusual. The new proposal runs independently across the whole photograph. The neural comparison below only checks whether models flag the same photograph.

| Physical defect | Annotated pixels | Fine overlap | Fine prediction | Fine Dice | Neural pair B Dice |
|---|---:|---:|---:|---:|---:|
| Bottle 049 | 1,533 | 1,014 | 1,040 | 78.82% | 12.08% |
| Connector 044 | 438 | 249 | 301 | 67.39% | 4.74% |

These were the only two of 18 zero-overlap physical cases with any recovery. Bottle 049 already had a misplaced 561-pixel prediction. An empty-mask fallback would leave that prediction untouched.

## How the proposal works

We reduce each dimension to a quarter of the inspection grid. At each position we estimate the normal mean and covariance of color, relative color, contrast and texture. The detector smooths the squared Mahalanobis distance and divides by the largest nearby validation score plus 20. This allows for variation around edges. Each validation photo is held out of its own local maximum when estimating the alarm threshold, twice the 95th percentile of validation peak ratios.

At the strongest relative peak above threshold we follow the connected region above one fifth of the peak's raw score and resize to the inspection grid. The same settings apply to all products. This statistical probe has hand-selected settings informed by examining the two development cases. It requires stable spatial appearance and can return only one connected region before resizing.

## Healthy photos flagged out of 575

| Product | Fine alone | At least one neural pair also alerts | Both pairs also alert |
|---|---:|---:|---:|
| Juice bottle | 2 | 1 | 1 |
| Breakfast box | 0 | 0 | 0 |
| Screw bag | 17 | 4 | 3 |
| Pushpins | 5 | 2 | 0 |
| Splicing connectors | 4 | 3 | 1 |
| Total | 28 | 10 | 5 |

Requiring either neural pair retains both recoveries. Requiring both loses connector 044. When we only fill empty baseline masks, the three policies recover one, one and zero defects respectively. Even the middle policy drops pooled structural Dice on pushpins from 85.16% to 84.68% because healthy predictions add false pixels. We kept the baseline unchanged. A useful next test would learn whether the specific candidate patch is consistent with nearby components. Whole-photo agreement leaves multiple false alarms.

## Reproduction

Use the five dataset directories from [the inventory setup](LIVE_INVENTORY.md) as positional arguments. The [recorded measurements](local_outline_results.txt) cover all 1,568 photographs in annotated, overlapping and predicted pixel order. The audit checks reference coverage and annotated areas and replays empty-mask fallback using pixel counts. It cannot verify spatial agreement between models.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m local_outline_check "$@" > /tmp/outline-rerun.txt
python -B -m local_outline_audit five_fresh_42.txt profile_vote_results.txt /tmp/outline-rerun.txt
python -B -m unittest tests.test_local_outline tests.test_profile_vote
```
