# Finding a short break in a moving part

The [earlier gap model](SITE_RIM.md) learned by looking at healthy components with sections artificially erased. It found about seven angular samples of damage on each of two broken parts. Its original alarm required more than 13 samples of total evidence in the first run. Lowering the threshold alone risks confusing shadows with breaks.

We now compare the brightness profiles at two angles around each component. For each separation we learn the largest difference seen anywhere on the healthy training and validation parts. If at least three of five separations exceed their limits on the same part, we use the gap network to highlight the affected angles. We allow half a rim width on either side of the learned band. This review only fills empty predictions after the [surface review](SITE_QUORUM.md).

The route and component template come from healthy examples. Only screw bags activated this check among the five products. Both runs share the seed 42 component selection and use separate gap networks. The angular representation, separations, majority rule and margin remain hand designed. We examined benchmark mistakes to choose them. This is a retrospective experiment.

## Results

| Damaged bag | Marked pixels | Overlap, seeds 42 / 7 | Predicted pixels | Dice |
|---|---:|---:|---:|---:|
| 016 | 531 | 86 / 85 | 117 / 120 | 26.54% / 26.11% |
| 038 | 102 | 82 / 82 | 119 / 119 | 74.21% / 74.21% |

Both predictions were previously empty. The network finds the opening in 016 but misses much of the bent metal. At separations of 5 or 9 samples out of 128, only 038 was recovered. At 6, 7 and 8 both were recovered. This makes the improvement on 016 sensitive to the range chosen. No other predictions changed.

Mean structural Dice per damaged bag rose from 75.30% to 76.53% in both runs. Complete structural misses fell from six to four on bags and from 31 / 27 to 29 / 25 across all five products. Healthy alarms stayed at nine of 575.

## Reproduction

Supply the five dataset directories in the roots array. The first command fits the new stage and compares proposed pixel counts with the archive. The second applies those proposals to previous counts and checks annotation sizes and sensitivity to individual photos. It does not retrain earlier stages.

```bash
python -m normal_parts.site_notch_check "${roots[@]}"
python -m normal_parts.site_notch_results "${roots[@]}"
python -m unittest tests.test_site_notch
```
