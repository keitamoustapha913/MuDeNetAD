# Does a full region still contain its usual mixture?

The [patch-location model](SITE_MIX.md) recovered ten missing logical warnings on breakfast boxes. It still missed nine of eleven changes in examples 003 through 013. Example 005 already had partial overlap before that stage, and the stage added overlap on 011. On example 003, one network outlined 41,012 pixels and the other 101,332. Both overlapped most of the marked area, but neither score passed the joint threshold.

## Separating the effects of boundaries and composition

We fit the existing patch-location networks with starts 42 and 7. We take the intersection of each pair of regions when it covers at least 4% of the image and 60% of the smaller region. This lets a smaller region survive even if the other model joined it to a neighbor. We use exactly these regions for two experiments.

- The control keeps the earlier twelve color and texture prototypes and measures joint changes in their amounts.
- The new network learns eight local appearance patterns from absolute color and relative channel intensities. It learns to reconstruct each patch with similar examples and receives a penalty for leaving patterns unused within individual good photos. This is a soft preference. It does not guarantee one appearance per ingredient.

We estimate how much of each pattern occurs in the region and how strongly it concentrates locally. Each measurement has a lower reference limit from good training and validation photos. A pattern with no measurable minimum cannot trigger an absence. A score of two means a measurement fell to half its normal minimum. The four measurements are mean probability, mean squared and fourth-power neighborhood probability, and peak neighborhood probability. The control uses the previous upper-limit ratios, so the numerical scales have different meanings.

All five collections are fitted. The main comparison follows the previous spatial route, leaving existing warnings, stationary sites and mobile inventories alone. A photo must cross the selected limit with both appearance fits. The two fits can pick different outlines. The eleven examples are used only for diagnosis after prediction. Method selection uses benchmark feedback.

## What improved?

A shortage warning requires both appearance networks to measure less than one quarter of the normal minimum for mean squared neighborhood probability. Four good photos per run crossed this limit. We added a confirmation check requiring at least one original region model to exceed its normal validation maximum for the joint amount comparison. This removed those four false alarms in both runs. The control proposes an outline on remaining blank photos when both joint distances on the intersected regions exceed 1.5 times their validation maxima. The thresholds and combination were selected retrospectively.

| Five-product comparison | Logical Dice (%) | Mean logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses | Physical misses | Good alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous experimental detector | 74.20 / 74.16 | 55.96 / 55.94 | 41.99 / 44.22 | 71.44 / 71.65 | 107 / 106 | 279 / 271 | 19 / 22 |
| Control on intersected regions | 74.09 / 74.05 | 56.24 / 56.22 | 51.68 / 53.42 | 72.16 / 72.32 | 102 / 101 | 273 / 264 | 19 / 22 |
| Shortage without confirmation | 74.64 / 74.60 | 57.04 / 57.02 | 40.20 / 42.34 | 71.71 / 71.91 | 100 / 99 | 279 / 271 | 23 / 26 |
| Confirmed shortage followed by control | 74.70 / 74.66 | 57.32 / 57.30 | 50.63 / 52.35 | 72.57 / 72.73 | 95 / 94 | 273 / 264 | 19 / 22 |

Pairs give starts 42 and 7. Both use the same region intersections and both require two positive decisions. Each start supplies its own outline. The combined comparison recovered nine logical box defects, two bottle defects and one connector defect per run. It left inventory predictions unchanged. The control accounts for the physical gains and scores better on pooled physical Dice than the combined method.

On breakfast boxes, logical Dice rose from 61.17% / 61.30% to 63.92% / 64.00%. Complete logical misses fell from 22 to 13 of 83. Within examples 003 through 013, the control alone retained overlap on two, while the combined approach reached eight. Examples 007, 010 and 012 still had no overlap. Two broad warnings on physically damaged boxes 029 and 074 missed the damage entirely. Mean structural Dice across all five collections was still only 20.01% / 21.85%. The main inspector is unchanged.

## Reproduction

Run `python -m normal_parts.site_presence_check` with the five product directories. Repeat with `--control` before the directories. Run `python -m normal_parts.site_presence_results` to replay the comparisons with archived previous predictions. An independent refit of `site_presence.inspect` on all 275 box test photos matched the first run's 17 added areas and overlaps. Nonempty incoming masks were represented by occupied placeholders and checked for preservation.
