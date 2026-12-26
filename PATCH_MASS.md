# When a whole object looks slightly unusual

Five screw-bag photos exposed a difference between two [patch networks](PATCH_BALANCE.md). The network at start 7 found all five objects. At start 42 the same stage found none. Later stages recovered some of the missing areas. On photo 067 the final warning was still empty at 42.

The strongest patch on 067 scored only 55% of the maximum on good validation photos at start 42. A connected area around that patch accumulated 172% of the largest regional score on those same good photos. We keep the original comparison between raw and color-adjusted appearances. We group neighboring patches using the existing growth boundary, subtract the learned local baseline and add the positive differences within each group. Each network uses the largest sum on 60 normal validation images as its limit.

## Testing the idea after the existing inspector

We held the [attachment inspector](ANCHOR_REVIEW.md) predictions fixed and filled only empty masks. Both baseline fits used the same 341 photographs. The two extra starts retrained only the patch network. All four regional checks recovered the same previously missed object at start 42. None changed the second inspector's output. No additional good bag was flagged.

| Patch start | Pixels found on 067 of 4,957 | Pixels highlighted | Structural Dice with inspector 42 |
|---|---:|---:|---:|
| 42 | 4,605 | 6,816 | 77.95% |
| 7 | 4,709 | 6,512 | 78.11% |
| 13 | 4,688 | 6,784 | 78.02% |
| 31 | 4,626 | 6,928 | 77.94% |

The earlier scores were 76.53% and 80.53%. With the same maximum-on-validation calibration, a single peak recovered 067 at only one start and also flagged a good bag at that start. Combining the peak and sum by geometric mean gave the same changes as the sum alone. These results concern one recovered photo. The procedure can favor large regions and still miss small defects. The original, less conservative peak rule recovered small defect 070 in three of four patch fits.

## Reproduction

Run `python -m normal_parts.patch_mass_check ROOT OUTPUT 42 7 13 31` with the screw-bag dataset and an existing output directory. Group the four compressed JSON records by seed as in `normal_parts_patch_mass.json.xz`. Run `python -m normal_parts.patch_mass_results` to check calibration, coverage and the original patch predictions at both main starts. The replay uses saved pixel counts. For a separate experiment, `python -m normal_parts.warning_cache ROOT SEED OUTPUT.bin.xz --regional` adds regional evidence earlier, allowing subsequent checks to adjust the outline. That operation can change existing predictions.
