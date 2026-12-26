# Finding narrow objects and following bent points

The [outline experiment](INSERT_OUTLINE.md) left two different problems. A thin foreign object was missed by one run. On bent pins, many warnings covered background between the visible point and the position where a straight point should have been. Recovering a missing object and tightening an existing outline require different checks.

## Small foreign objects

We trained a second segmentation network on narrow shaded inserts with a varying taper. The training targets came from the generated shapes. Using all its proposals would have introduced false alarms on good trays and replaced correct logical warnings. We kept a proposal only when its strong response covered more than half the learned body area, a broader response covered most of that strong region and the broad mask was larger than the previous prediction. Both response thresholds use good validation examples.

## Bent points

We simulated turns by rotating the outer portion of a normal point around a random pivot. Rotation keeps its length fixed. A network learned to identify both the original and the displaced areas. Directly replacing predictions from this network reduced structural Dice. We use its evidence to help check earlier point warnings.

For the outline itself, we follow a bright path outwards from the end of the body. At each radius, the tracker compares nearby directions. A continuous path with good contrast scores higher than one that jumps between bright spots. The tracker needs visible support along at least three quarters of its path. It then draws the displaced portion and the corresponding straight portion. The check runs on candidate gaps from the [learned end classifier](END_PROFILE.md).

The coverage requirement matters. With sparse evidence the tracker could follow a tray divider next to a missing tip. We also tested a later start and a thinner line. These are manually chosen settings selected with feedback from benchmark errors.

## Checking false alarms

When the previous prediction is exactly the original point detector's mask, the new detector requires another warning from the end profile or the pivot network. The pivot check confirms the presence of a warning somewhere in the photograph. It does not require the two masks to coincide. When the prediction is exactly the generic surface detector's mask, an independent textured-insert prediction must overlap it. This last change affected only one photo across the two main runs. Its benefit needs testing on new data.

## Replay controls

Each row removes or changes one check while holding the others fixed. Scores are structural Dice. The expected decisions were computed from per-photo pixel counts. Full training is needed to verify the additional spatial comparisons performed by the integrated code.

| Configuration | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous outline model | 83.38% | 82.81% |
| Without narrow inserts | 84.72% | 83.77% |
| Without curve tracing | 84.79% | 84.39% |
| Without point confirmation | 84.77% | 84.83% |
| Without surface confirmation | 84.77% | 85.09% |
| Later start of the bend | 85.10% | 84.96% |
| Thinner line | 84.86% | 84.72% |
| Selected combination | 85.23% | 85.09% |

## Reproduction

Use the pushpin dataset as ROOT. Use separate existing output directories for each experiment. Repeat the seeded commands for seed 7. The end profiles and path search are deterministic.

```sh
python -m normal_parts.slender_insert 42 ROOT NARROW_DIR
python -m normal_parts.pivot_trace 42 ROOT PIVOT_DIR
python -m normal_parts.curved_trace ROOT curves.json.xz
python -m normal_parts.repeated_inspector_check 42 ROOT LIVE_DIR --traces
python -m normal_parts.repeated_inspector_check 13 ROOT EXTRA_DIR --traces
```

The seeded stages are stored as pairs of compressed JSON reports grouped by seed. The extra fit uses a single report. The models learn from good photos. All three starts use the same test images. The additional start measures sensitivity to training randomness on a familiar benchmark.

## How sensitive are the results to restarting training?

| Seed | Logical Dice | Structural Dice | Combined Dice | Mean per damaged tray | Damaged trays missed | Good trays flagged |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 88.21% | 85.23% | 88.17% | 79.68% | 0/81 | 0/138 |
| 7 | 87.80% | 85.09% | 87.76% | 79.85% | 0/81 | 0/138 |
| 13 | 86.27% | 18.33% | 84.21% | 62.23% | 18/81 | 18/138 |

Both main fits reproduced the expected pixel counts across 620 evaluations. They touched all 91 logical defects each. The additional fit missed one logical defect. In the first two runs, leaving out one damaged photo at a time brought structural Dice down to 85% or less in 8 and 18 of the 81 comparisons respectively. These narrow passes and the large drop on the third start rule out a claim of stable performance.

Run `python -m normal_parts.trace_results` to check the main fits and `python -m normal_parts.trace_audit` for the three starts and deletion checks.

## Investigating the failed start

In the separate thin-object run at seed 13 (`normal_parts_slender_seed13.json.xz`), the broad mask matched the final hit and prediction counts on 15 good trays, 14 damaged trays and one logical case where it covered more than 4,000 pixels and exceeded twice the size of its high-confidence core. For example, on good/002 the proposal grew from 532 pixels to 6,385. Matching counts alone cannot establish that masks were identical.

The experimental `--supported-traces` option rejects growth beyond twice the core area and continues with the remaining checks. This manually chosen bound uses no product coordinates. The original `--traces` option preserves the published comparison. Repeat both at seeds 42, 7 and 13 to measure the effect. For a breakdown of the original stages run `python -m normal_parts.trace_sources 13 ROOT SOURCE_DIR`. The table above excludes the experimental bound.

## Can generated examples set the outline threshold?

We placed a synthetic thin object on each normal validation image. We scored the entire image at 17 thresholds, so any highlighted background counted against the network. The original, unchanged threshold reproduced the stored broad candidate counts on all 930 evaluations. For the comparison we kept the original decisions about which photos to change and substituted the new outlines where the original broad counts matched the final output and the strong core passed the size check. This replay cannot establish mask identity.

| Start | Selected threshold | Practice Dice | Structural Dice in replay | Good trays flagged |
|---|---:|---:|---:|---:|
| 42 | 2 | 92.48% | 83.94% | 0 |
| 7 | 1.5 | 94.52% | 84.50% | 0 |
| 13 | 3.5 | 89.19% | 58.20% | 18 |

Shrinking the outlines reduced the damage from oversized warnings on the third start. It still missed 19 damaged trays, one more than before. Both main runs fell below target. We kept threshold selection experimental.

The separate stage audit at start 13 reproduced all 310 original final counts. Before adding the texture and thin-object checks, the inspector already flagged nine good trays and missed two damaged ones. After the texture check those counts rose to ten and five. Filtering only thin-object predictions cannot address all of these errors.

Run `python -m normal_parts.calibrated_insert SEED ROOT OUTPUT` at each of the three starts and their next two consecutive integers. The first three reports are grouped in `normal_parts_calibrated_insert.json.xz` and the six others in `normal_parts_extra_starts.json.xz`. Use `python -m normal_parts.calibration_results` for the threshold replay.

A second experiment scores each candidate network at the original strong threshold of 2. Each start uses its own generated examples, so variation includes the difficulty of those examples. The candidate with the highest practice Dice supplies the thin-object masks, keeping the growth bound. Run `python -m normal_parts.practice_selection` for the choices and use `--practice-selection` in the integrated inspector to retrain. Starts 42, 7 and 13 selected 44, 7 and 14 respectively. These choices precede evaluation of the integrated results.

## Verification of the growth limit

We retrained the full pipeline with `--supported-traces` on all three starts. Run `python -m normal_parts.supported_results` to check the original stages and compare each prediction with the integrated reruns.

| Start | Structural Dice before | After | Logical Dice after | Combined Dice after | Damaged trays missed after | Good trays flagged after |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 85.23% | 85.23% | 88.21% | 88.17% | 0/81 | 0/138 |
| 7 | 85.09% | 85.09% | 87.80% | 87.76% | 0/81 | 0/138 |
| 13 | 18.33% | 80.52% | 88.06% | 87.98% | 4/81 | 2/138 |

The first two runs matched all 620 previous pixel records. The third changed 33 of 310 records. Every change corresponded to an oversized proposal. It recovered 14 damaged trays and the missed logical defect without losing any previously detected defect. Mean Dice per damaged photo rose from 62.23% to 75.27%. Across 5,000 resamples of the good and damaged photographs, only 1.32% cleared 85% structural Dice for this start. We designed the limit after seeing the third run fail.

An exploratory combination chooses the entire prediction with the middle number of highlighted pixels per photograph. With starts 42, 7 and 13 in that order, this reached 85.19% structural Dice and 79.88% mean per damaged tray. It flagged no good trays and overlapped all 172 defects. The choice uses only predicted sizes, so the archived counts suffice to score it. It costs three fits and can preserve a wrongly located warning. We reserved starts 17, 23 and 31 for a second comparison on the same photographs.

## Do the improvements survive new training starts?

We kept the growth limit and repeated training from scratch on the same good photos with three additional seeds. All three used the repeated-component route. Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --supported-traces` at starts 17, 23 and 31. The three reports are grouped by seed in `normal_parts_supported_extra.json.xz`.

| Training starts | Logical Dice | Structural Dice | Combined Dice | Damaged trays missed | Good trays flagged |
|---|---:|---:|---:|---:|---:|
| 17 | 86.73% | 76.68% | 86.59% | 9 | 1 |
| 23 | 74.61% | 15.64% | 72.11% | 18 | 5 |
| 31 | 87.24% | 83.93% | 87.20% | 5 | 0 |
| Median of 42, 7, 13 | 87.90% | 85.19% | 87.86% | 0 | 0 |
| Median of 17, 23, 31 | 86.90% | 81.71% | 86.83% | 6 | 0 |

At start 23 one warning covered 28,975 pixels and missed the entire 945-pixel defect. The growth limit alone did not prevent that failure. For all 20 triples of the six starts, we used the first prediction with the median area in the order 42, 7, 13, 17, 23, 31. All triples cleared 80% logical and combined Dice. Each overlapped all 91 logical defects and flagged none of the 138 good trays. Only two cleared 85% structural Dice, with structural scores ranging from 81.18% to 85.72%. The triples share models and photographs. They do not constitute 20 independent trials.

Separately, a full fit at start 13 using `--practice-selection` achieved 88.08% logical, 81.25% structural and 87.99% combined Dice. It flagged one good tray and missed four damaged trays. It remains below the structural target.

Run `python -m normal_parts.median_inspector` to reproduce the scores from saved counts. The median rule is a designed fallback requiring three trained inspectors. It uses no test labels to choose a prediction. These results remain specific to the development benchmark.

## When both masks are too large

At seed 23, independent refits of the thin and textured insert networks showed that 13 warnings larger than 4,000 pixels matched the thin network's broad hit and prediction counts. These included all five false alarms on good trays. None of those large final counts matched the texture network's preferred raw mask. Count matches alone cannot establish that the same pixels were selected.

On good tray 002, the strong core contained 10,824 pixels and the broad warning contained 9,595. Both were already much larger than an ordinary component. On damaged tray 063 the broad mask missed every marked pixel while the core covered 586 of 945. The two masks start from different peak maps, so the strong mask need not be contained in the broad one.

The experimental `--local-traces` option also rejects a proposal if either mask exceeds twice the typical component area estimated on normal training photos. This multiplier is manually chosen. A genuine large foreign object may also be rejected, so all six starts need checking. The earlier comparisons remain unchanged. The two seed 23 diagnostics can be reproduced with `python -m normal_parts.slender_insert 23 ROOT OUTPUT` and `python -m normal_parts.textured_insert 23 ROOT OUTPUT` in different output directories.

## Six complete reruns with the component-size limit

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --local-traces` at starts 42, 7, 13, 17, 23 and 31. Run `python -m normal_parts.local_trace_results` to compare the 1,860 records with the earlier growth limit.

At seed 23 the limit changed the 13 warnings identified above. It removed all five false alarms on good trays, recovered seven damaged trays and preserved every previously detected defect. The other five runs matched all 1,550 previous records.

| Seed 23 | Growth limit | Both limits |
|---|---:|---:|
| Logical Dice | 74.61% | 75.39% |
| Structural Dice | 15.64% | 47.80% |
| Combined Dice | 72.11% | 74.84% |
| Damaged trays missed | 18/81 | 11/81 |
| Logical defects missed | 4/91 | 4/91 |

The score increase on logical cases came entirely from removing false positives on good trays. No logical defect mask changed. The median of 17, 23 and 31 reached 81.81% structural Dice, up from 81.71%. Only two of 20 triples cleared the structural target. The remaining large errors call for checking earlier stages of component discovery.
