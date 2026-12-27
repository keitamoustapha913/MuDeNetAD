# What remains after accounting for the usual parts?

Reflections resemble long metal objects in a bag. A screw has another clue. Its threads repeat. We align isolated long components from good images and look for a frequency that stands out from its neighbors. The normal training set gave 18 repetitions in 80 pixels. We search for this texture in twelve directions and exclude the likely shafts and compact components.

We measure the largest remaining bright patch and the largest textured patch. A bright patch larger than the normal validation maximum takes priority. Otherwise a textured patch must exceed 1.5 times its own maximum. When neither qualifies we keep the earlier prediction. The filters, thresholds and priority are hand designed. This is a computer vision experiment on the only collection with the earlier moving motif model.

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Prior | 6.98% | 5.27% |
| Bright only | 18.69% | 12.13% |
| Texture only | 16.38% | 10.32% |
| Both | 26.32% | 16.53% |

Mean structural Dice per damaged bag rose from 4.61% to 7.96% and from 4.87% to 8.30%. Complete misses fell from 69 of 82 to 68 and 66. Neither run flagged a good bag. Logical Dice fell by less than 0.04 percentage points in each run. Large objects account for much of the gain. This remains a retrospective development result.

Run `python -m normal_parts.remnant_results` to replay the archived candidate counts against prior predictions. The prototype used 80/18 for the filter period, independently confirmed by the training estimator. To regenerate candidates with the estimator, run `python -m normal_parts.remnant_check .artifacts/cross/screw_bag OUTPUT` with an existing empty directory, then `python -m normal_parts.remnant_results OUTPUT`.
