# Which end of a component is missing a part?

The earlier [end direction experiment](BAG_TRANSFER.md) exposed a problem. The inspector often sees the long body of a part but cannot find the attached landmark. To avoid missing the defect, it marks both ends. On three damaged bags, half the highlighted area was on the wrong side.

## Learning from normal photos

We temporarily hide one landmark coordinate in each good photo. The existing neural texture detector looks for a body left unexplained by the other landmarks. The hidden coordinate tells us which end normally meets the landmark. We store an aligned patch of the opposite end and measure the gap from the first end to the hidden landmark. Only successful matches contribute. We collected 709 examples at start 42 and 716 at start 7. The median offsets were 17.99 and 18.37 pixels. The old rule used one radius, or 20 pixels here.

During inspection, we compare brightness and edge patterns at both ends with the five closest examples. We allow small shifts to account for imperfect alignment. The end that looks less like an intact tip is the candidate for a missing landmark. We also learn the convex hull of normal landmark positions. If only the other candidate lies inside it, we switch ends. The hull and patch matching are engineered decisions. The positions, offsets and examples come from good photographs.

## Is appearance sufficient?

On good validation photos, both fits identified the intact tip on 119 of 119 pairs. The real landmark was still visible even though its coordinate was hidden. On damaged bag 024 both fits chose the wrong end. One candidate fell outside the learned region. Applying the position check corrected it. Two alternative controls selected the closest observed pair of positions, or the five closest pairs on average. All three spatial rules made the same decisions on the three affected photos.

| Structural Dice on the earlier color abundance inspector | Start 42 | Start 7 |
|---|---:|---:|
| Original two ends | 70.47% | 73.61% |
| Learned offset, keep both ends | 70.60% | 73.69% |
| Learned offset, choose by appearance | 70.76% | 73.86% |
| Learned offset, check position too | 71.56% | 74.60% |

The replay matches prior warnings by area and overlap counts. It changes only damaged bags 024, 030 and 040. Each warning shrinks from 2,514 to 1,257 pixels. Correctly highlighted pixels increase on all three cases. The 95% resampling intervals for pooled gains extend from zero to +2.51 and +2.28 points. We used these same failures to develop the correction. Its behavior on unseen defects is unknown.

## Reproduction

Run `python -m normal_parts.tip_memory_check SEED ROOT OUTPUT` with starts 42 and 7. Group the two reports by seed to reproduce `normal_parts_tip_memory_pose.json.xz`. The earlier archive without spatial controls is `normal_parts_tip_memory.json.xz`. Run `python -m normal_parts.tip_memory_results` to verify that both fits reproduced the appearance results and to compare position rules.

## Two extra starts

We reran the candidate finder and tip check at starts 13 and 31. Both used 713 training pairs. The appearance check identified the intact tip on 119/119 and 118/118 validation pairs respectively. Start 13 proposed six regions including a good bag. On bags 024, 030 and 040 the position check increased correct pixels from 1,058 to 1,103, 757 to 835 and 1,209 to 1,239 respectively, while halving predicted area. At start 31 the candidate finder passed no photos to the tip check. No downstream correction is possible without a proposal. These two runs evaluated only the candidate stage. They cannot establish final detector scores at these starts.

Run the same candidate command with 13 and 31 to reproduce the grouped `normal_parts_tip_extra.json.xz` archive.

## Full detector with both corrections

We refit the complete inspector twice with the [outline extension](PROMPT_OUTLINE.md) and position check together. Relative to the outline stage alone only bags 024, 030 and 040 changed. Both integrated runs reproduced the expected route and per-photo marked area, overlap and prediction area across all 682 evaluations.

| Screw-bag metric | Start 42 | Start 7 |
|---|---:|---:|
| Logical Dice | 96.58% | 96.30% |
| Structural Dice | 72.21% | 75.42% |
| Combined Dice | 96.13% | 95.89% |
| Mean structural Dice per damaged photo | 58.51% | 63.95% |
| Completely missed damage | 19/82 | 14/82 |
| Good bags flagged | 5/122 | 6/122 |

Compared with the earlier color abundance inspector, the 95% resampling intervals for the total structural gain were +0.42 to +3.45 and +0.59 to +3.34 percentage points. These intervals describe variation among benchmark photos. They do not account for choosing improvements based on the same benchmark. The number of complete misses stayed unchanged. The next limitation is finding damage that produces no correct warning in either fit.

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --spatial-tip` for 42 and 7. Run `python -m normal_parts.tip_progress` to verify the grouped `normal_parts_spatial_tip_live.json.xz` archive and recompute the five-product comparison using previously verified results on the unchanged routes.
