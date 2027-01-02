# Learning which attachment positions belong together

The [connection model](SHARED_LINK_TRACE.md) missed 16 of 108 logical connector defects. Reviewing the largest pixel errors showed a recurring problem. Eleven misses had a wire attached at different positions on the two ends. A curved wire could bring the two measured heights close together farther from the ends. For a healthy wire, bending could also make the heights look different.

## Learn a relationship between repeated positions

1. Reuse the [repeat spacing](SHARED_PART_ROWS.md) learned from healthy parts. Both seeds recovered 15 pixels at half resolution. Estimate how many positions fit across each end by rounding its width divided by this spacing. Require matching counts of at least two.
2. On each side, measure colorful pixels between 1.1 and 2.1 repeat intervals from the part center toward the other end. Express their transverse positions in repeat intervals relative to the first site. Use the 10th, 50th and 90th percentiles and the number of sites as inputs. Round the median to estimate a site identity.
3. Train a small network with 48 hidden units to predict the opposite site's identity. Each of the 96 healthy training photos provides two examples. This gives supervision without hand labeling the sites. Compare with always predicting the same site, and with shuffling target identities within each group of equal size.
4. Require usable measurements on at least 80% of each healthy split and both predictions correct on at least 95% of usable photos in each split. The shuffled predictor failed the second check and retained the previous outputs.
5. If both directions disagree with the observations, highlight the band between the observed sites, extended by three quarters of an interval on either side. Keep the prior result for ambiguous observations, short spans, unsupported counts and agreements.

The spacing and relationship are learned. The sampling windows, rounding, assumption of regularly spaced sites, eligibility thresholds and outline shape are engineered. Reviewing test errors informed these decisions. This is a standalone retrospective experiment.

## Results on real connector images

Pairs show seeds 42 and 7. A hit requires one correctly highlighted pixel. The two predictors both matched every training and validation photo. Shuffled targets gave 17 / 7 of 96 training matches and 7 / 10 of 60 validation matches.

| Method | Logical hits of 108 | Logical Dice | Mean logical Dice per photo | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 92 / 92 | 87.301 / 87.321% | 60.196 / 60.286% | 86.705 / 86.650% |
| Same site | 103 / 103 | 91.360 / 91.381% | 72.471 / 72.562% | 90.596 / 90.544% |
| Learned relationship | 103 / 103 | 91.360 / 91.381% | 72.471 / 72.562% | 90.596 / 90.544% |

The learned check changed overlap or predicted area on 25 logical photos, recovered 11 complete misses and lost no hits. It left physical localization at 75.370 / 73.657% Dice with 38 / 40 hits of 85. Healthy alarms stayed at 0 / 1 of 119. Five logical defects still had no overlap in either run.

## Did the network need the same-position rule?

On the original product there was no measured advantage over using that rule. To test whether the predictor can learn a different mapping, we reversed the order of the measured positions on one side, preserving the percentile order. We retrained and tested on the corresponding healthy validation measurements.

| Predictor | Correct on both ends out of 60 |
|---|---:|
| Same site | 12 / 12 |
| Shuffled targets | 5 / 10 |
| Learned relationship | 60 / 60 |

This [control](shared_contacts_control.txt) changes measurements after image processing. It tests the mapping in isolation. It provides no evidence of transfer to an unseen product or of localization quality on new defects.

## Reproduction

The [report](shared_contacts_results.txt) follows the [earlier conventions](SHARED_LINK_TRACE.md#reproduction). Contact rows show correct and eligible training counts, correct and eligible validation counts and activation. Changed rows compare with the combined path and gap check. Only connectors qualified after healthy pair discovery. The other four collections retain their archived scores. The main inspector is unchanged.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.artifacts/vision/bin/python -B -m normal_parts.shared_contacts_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_contacts_results.txt -
.artifacts/vision/bin/python -B -m normal_parts.shared_contacts_control \
  .artifacts/five/splicing_connectors | diff -u shared_contacts_control.txt -
```
