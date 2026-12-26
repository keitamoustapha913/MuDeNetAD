# What made both screw-bag runs miss the same damage?

Both [position-aware fits](TIP_MEMORY.md) missed 14 of the same 82 damaged bags. Nine had no warning in either fit. Four had a warning in the wrong place at one start, and one had a misplaced warning at both starts. A correction that only grows existing regions cannot help the nine silent cases.

## Training on altered good photographs

The network learns from crops of normal photos. We estimate the background from the median of a subset of good training images. We choose locations where material appears brighter than that background and remove small irregular patches by blending the background back in. The second version also smooths and changes the brightness of material while leaving the underlying object in place. Both see intact crops. During inspection we average four rotated views and compare both the strongest pixel and the confidence summed over a connected region against maxima from good photos.

We tested using the prediction only when the inspector was silent, and replacing earlier predictions whenever the new check fired. The table shows the validation limits without dilation. Each row uses all 341 photos for each of two training starts.

| Replacement rule | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Previous inspector | 72.21% | 75.42% |
| Removal training, peak | 71.20% | 75.42% |
| Removal training, connected confidence | 60.66% | 72.20% |
| Mixed training, peak | 71.47% | 71.13% |
| Mixed training, connected confidence | 66.86% | 68.34% |

At start 42, removal training recovered 199 of 216 marked pixels on bag 029 with the peak check. Mixed training recovered 1,006 of 1,165 on bag 014 with connected confidence. Neither repeated at start 7. Both bags already had a misplaced warning at start 42. The fallback recovered no complete misses at either start. We excluded broad replacement and the fallback.

On bag 068 both models highlighted material beyond the previous hit count of 1,562 out of 4,985 pixels. Counts alone cannot establish that the models agree about location. We therefore check the actual masks separately.

## Reproduction

Use the screw-bag dataset as ROOT and separate output directories for each experiment. Repeat for seeds 42 and 7. Each archive groups the corresponding reports by seed. The `--save` flag preserves local weights for subsequent spatial comparisons.

```sh
python -m normal_parts.local_break SEED ROOT MIXED --save
python -m normal_parts.local_break SEED ROOT ERASE --erase --save
python -m normal_parts.local_break_results
python -m unittest tests.test_local_break
```

The two objectives use the same starting seeds and initial sampling scheme. The different augmentation paths consume random draws differently. The comparison uses the same benchmark that guided development.

## Are high scores on good photos masking smaller defects?

We tried two corrections. First, every 100 training steps we scanned 64 good training photos and collected the strongest responses from 16 of them. Three clean crops per batch then came from these difficult locations. With the validation peak check, the fallback recovered bag 077 at start 42 but its warning covered 21,048 pixels for a 1,197-pixel defect. Structural Dice fell to 67.11%. Start 7 recovered nothing and reached 75.23%. Using connected confidence reduced the first score to 50.23%, including a 62,294-pixel warning on good bag 092.

Second, we recomputed batch normalization statistics on complete good training photos in place of the mixture of clean and modified crops. We froze learned weights and recalibrated both alarm limits. No fallback recovered a missed defect at either start, and the validation peak check added three alarms on good bags for the mixed model at start 7. We retained the original models for the spatial comparison.

We repeated the two original training procedures at both starts. All four compressed reports matched byte for byte. Run the following alongside the commands above, then repeat `python -m normal_parts.local_break_results`.

```sh
python -m normal_parts.local_break SEED ROOT MINED --mine
python -m normal_parts.scene_calibration SEED ROOT SCENE_MIXED MIXED mixed
python -m normal_parts.scene_calibration SEED ROOT SCENE_ERASE ERASE erase
```

## Can agreement improve an existing warning?

We regenerated the earlier inspector masks and verified the pixel counts on all 682 evaluations. We repeated both local training procedures at both starts. All four compressed reports matched the original files byte for byte. We then checked where the two new predictions overlapped the earlier warning.

Using the training limit on connected confidence and adding both masks only when all three warnings shared a pixel improved structural Dice from 72.21% to 73.32% and from 75.42% to 76.17%. Only damaged bag 068 changed. Restricting the extension to pixels supported by both new models reached 72.90% and 75.62%. With the validation limit, the larger extension also changed bag 044 at start 7 and scored 75.82% overall on damaged bags in that run. No variant recovered a complete miss. A gain concentrated in one photograph is weak evidence for adding two networks to the shared inspector. The main table excludes this experiment.

Run the cache command for both starts. MIXED and ERASE must contain the saved weights from the commands above. Run the final two commands once from the repository root with a fresh output path for the archive.

```sh
python -m normal_parts.warning_cache ROOT SEED CACHE/SEED.bin.xz --spatial-tip
python -m normal_parts.break_agreement ROOT CACHE MIXED ERASE normal_parts_break_agreement.json.xz
python -m normal_parts.break_agreement_results
```
