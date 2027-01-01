# Can another region explain what belongs here?

The [global totals experiment](SHARED_TOTALS.md) often stayed silent. One potential limitation is that changes in different places can cancel. We tested whether matching normal reference photos on the other parts of the product helps predict a region. This is a standalone experiment. No hybrid warnings or real defect labels enter training or calibration.

## Predicting from other regions

We refit the earlier neural patch encoder on normal bottles, boxes and bags. Its weights stay frozen for pushpins and connectors. Each product still supplies its own healthy training bank and validation limits. The [pair selector](normal_parts/shared_pairs.py) partitions a 32 by 32 patch grid into 16 equal regions. No component coordinates or names are supplied.

For each region, we average the 64 visual weights and take square roots. The distance between two region descriptions determines how much one photo contributes to the prediction for another. We apply a softmax to negative squared distances divided by the squared distance to the twelfth nearest reference. The following comparisons share this encoder.

- **Site** averages all healthy reference patches at the target position.
- **Paired** selects the other region that best predicts the target region on training images with each query photo excluded from its own references. The fractional reduction in squared error, clipped to zero through one, controls interpolation between site and matched predictions.
- **Shifted** uses the paired weights from the previous photo in sorted order, wrapping around. This batch control can reflect ordering effects. It is excluded from deployment comparisons.
- **Other** matches references using the summed distances over all 15 other regions.
- **Excess** keeps the positive increase in patch error from site to paired.

Patch errors measure Euclidean distance from the prediction divided by normal variation at that position, with a floor of 0.05. We average over three by three patches. Each method uses the highest healthy validation response as its alarm limit and grows connected regions above the healthy 95th percentile. We score against annotations at the same inspection resolution as the earlier experiments.

## Real benchmark

Values show seeds 42 / 7. The paired prediction reduced average healthy error relative to site and shifted predictions in all ten collection and seed comparisons. The strongest effect occurred on bottles. Matching can exploit shared lighting, so this alone does not establish semantic reasoning.

| Standalone method | Logical Dice | Mean logical Dice | Logical overlaps / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Site | 11.31 / 10.10% | 5.72 / 5.32% | 71 / 64 | 18 / 16 |
| Paired | 12.95 / 11.23% | 6.43 / 5.90% | 63 / 55 | 16 / 10 |
| Shifted control | 8.45 / 7.20% | 4.54 / 4.59% | 66 / 68 | 20 / 23 |
| Other | 13.97 / 11.71% | 6.77 / 6.12% | 67 / 57 | 9 / 10 |
| Excess | 4.95 / 5.04% | 2.99 / 3.02% | 54 / 51 | 11 / 13 |

We also used the other-region prediction only when the earlier one-total transfer model produced no outline. This compares the same photos and encoder training setup. Logical Dice improved from 30.15 / 29.61% to 32.02 / 30.66%. Mean logical Dice improved from 9.46 / 11.17% to 12.98 / 13.69%. The additional 32 / 23 logical overlaps cost 9 / 10 extra healthy alarms. This is a count replay with no competing outlines on changed photos.

## Controlled exchanges

We [changed encoded regions](normal_parts/shared_pairs_probe.py) on 305 healthy validation photos. A within-photo swap preserves the total of every raw visual weight, although downstream nonlinear transformations can change. Site and paired alarms fired on 159 / 142 and 161 / 142 swaps, respectively. A location change alone can explain much of this response.

For the other test we copied a region from the same position in the previous healthy photo. We compared the inner six by six patches to the identical content in the donor, excluding the smoothing border. The site error stayed unchanged. Paired error rose on 222 / 230 of 305 examples, but no peak crossed its healthy alarm threshold. The excess method raised 30 / 31 alarms, with 17 / 15 peaks in the replaced region. These swaps can be compatible. The numbers measure sensitivity to intervention, not accuracy on known defects.

## Does a change in scoring help?

The [second experiment](normal_parts/shared_lift.py) uses cross-entropy between the observed visual weights and the predicted weights. This penalizes assigning little probability to an appearance that has substantial observed weight. We compare position and paired predictions with identical scoring and thresholds fitted separately by the same procedure. We reserve even-indexed healthy validation photos for estimating the mean and spread of conditional score differences at each patch. Odd-indexed photos set alarm limits for all six variants. This changes the calibration sample relative to the first experiment. Only comparisons within this second experiment isolate the effect of pairing under this score.

| Product | Logical Dice using position | Logical Dice using a partner | Paired logical overlaps | Paired healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottles | 25.84 / 30.31% | 40.64 / 43.26% | 81 / 98 | 3 / 5 |
| Breakfast boxes | 3.94 / 42.93% | 41.69 / 44.48% | 15 / 17 | 1 / 3 |
| Screw bags | 0.64 / 0.00% | 0.96 / 0.03% | 3 / 1 | 9 / 0 |
| Pushpins | 2.27 / 2.36% | 2.89 / 2.91% | 18 / 18 | 19 / 21 |
| Splicing connectors | 16.89 / 17.37% | 19.49 / 19.90% | 12 / 12 | 0 / 0 |
| All | 9.69 / 19.52% | 22.33 / 23.77% | 129 / 146 | 32 / 29 |

Pairing improved pooled logical Dice in all ten matched comparisons. Mean logical Dice across all defective logical images rose from 5.61 / 8.99% to 11.89 / 13.50%. The paired method still touched only 129 / 146 of 561 logical cases. Its structural Dice was 7.66 / 8.46% and combined Dice 20.90 / 22.34%. Connector overlap fell from 14 to 12 despite higher pooled logical Dice. Breakfast box sensitivity to seed and high pushpin false alarms warrant particular caution.

Using the paired cross-entropy method only on empty one-total predictions raised logical overlaps from 135 / 168 to 201 / 246 and logical Dice from 30.15 / 29.61% to 31.97 / 32.43%. Healthy alarms rose from 18 / 48 to 48 / 74. These models remain separate from the hybrid benchmark.

Averaging the difference between paired and site cross-entropy over entire regions detected 32 / 33 of 152 controlled substitutions, with 21 / 22 peaks in the changed region. Paired cross-entropy alone detected only 6 / 7 with two correctly placed peaks per seed, yet performed far better on real logical defects than the regional difference score (5.43 / 7.35% logical Dice). Artificial exchanges alone would favor the wrong deployment choice. The weak results on freely moving bags motivate replacing fixed spatial regions with repeatable object-centered observations.

## Reproduction

Run in the vision environment. Reports check annotation sizes against the earlier transfer results. Each score array lists pooled logical, mean logical, pooled structural and pooled combined Dice, logical overlaps and healthy alarms. The last array uses the method only on empty one-total predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m normal_parts.shared_pairs_check "$seed" "${roots[@]}" | cmp - "shared_pairs_$seed.txt" || exit 1
    python -B -m normal_parts.shared_pairs_probe "$seed" "${roots[@]}" | cmp - "shared_pairs_probe_$seed.txt" || exit 1
    python -B -m normal_parts.shared_lift_check "$seed" "${roots[@]}" | cmp - "shared_lift_$seed.txt" || exit 1
done
python -B -m normal_parts.shared_pairs_report
python -B -m normal_parts.shared_lift_report
python -B -m unittest tests.test_shared_pairs tests.test_shared_totals
```
