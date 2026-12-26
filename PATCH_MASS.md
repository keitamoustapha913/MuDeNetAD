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

## Where the check belongs

We refit both complete inspectors with the regional proposal available before the later component and outline checks. Structural Dice rose to 78.26% at 42 but dropped to 79.73% at 7. Both fits overextended the warning on 069. At 7, highlighting 3,143 more pixels bought only 276 more correct pixels. The early intervention also worsened 035 at 7. Run `python -m normal_parts.regional_progress --early --verify ROOT CACHE` with the two packed regional predictions to check the archive.

We retained the final fallback instead. It uses the patch network already fitted for the mobile route and leaves every existing warning alone. We refit the patch network at each main start, recomputed the normal validation limit and applied the fallback to the packed attachment predictions. All 682 per-image count triples matched the late replay. This checks separately fitted stages. We did not retrain the complete late pipeline in a single invocation.

| Screw-bag metric | Start 42 | Start 7 |
|---|---:|---:|
| Structural Dice | 77.95% | 80.53% |
| Mean per damaged image | 66.57% | 70.57% |
| Complete structural misses | 13/82 | 9/82 |
| Good bags flagged | 5 | 6 |

Run `python -m normal_parts.regional_rescue ROOT ANCHOR_CACHE SEED` for each seed with the attachment cache. Use `python -m normal_parts.regional_progress` for the shared table. For a fresh complete fit use `python -m normal_parts.warning_cache ROOT SEED OUTPUT.bin.xz --regional-rescue`. The placement was chosen using benchmark outcomes. Generalization remains untested.
