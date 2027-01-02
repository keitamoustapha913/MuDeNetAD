# Finding the missing part from a broken piece

On pushpin photo 000 the [previous detector](SHARED_SITE_CONTACT.md) marked 528 pixels in seed 42. Only nine overlapped the missing material. A short piece can have a different center and point in a different apparent direction from the intact object. Aligning the whole object to that piece can put the warning on the wrong side.

## Learning where the rest belongs

1. Screen all five products for a stable count of colored regions. Only pushpins qualified. Across 96 healthy training photos and 69 healthy validation photos, the smallest healthy body covered 132 pixels in the half-resolution image.
2. Sort the colored regions by size and look at the last one needed to reach the learned count of 15. Consider it a fragment if it covers at least a third of the healthy minimum but less than the minimum. This retains pieces that an earlier filter discarded while ignoring tiny specks. Eleven damaged photos qualified.
3. Align 1,440 healthy bodies. Use brightness beyond the colored silhouette to estimate which end has an extension. Simulate a break at either end by keeping approximately 35–90% of the body. Center the crop on the remaining piece and rotate it randomly.
4. Train a small network to predict the direction of the missing piece and which end broke off. The targets come from the simulated edit. A second version sees the surrounding brightness pattern as well. A third keeps background detail outside the recurring object footprint when cutting the simulated examples.
5. Find the cut in the average healthy shape that leaves about as much material as we see. Put the surviving part at the observed center, rotate the shape to the estimated angle and highlight the missing part. This replaces the earlier prediction on qualifying photos.

A shape-only comparison tries both ends at every five degrees and picks the closest match. The guided comparison restricts this search to within 30 degrees of the network estimate. For voting, rotate a fragment 16 ways and rotate the predicted directions back before averaging. The final fitting step keeps the predicted end and adjusts the angle by up to 15 degrees to match the visible outline.

## Results on 310 pushpin photos

Pairs are seeds 42 and 7. Mean Dice gives every damaged tray equal weight. A hit means there was at least one correct pixel.

| Method | Structural Dice | Mean structural Dice | Hits of 81 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous prediction | 70.818 / 66.818% | 60.497 / 60.040% | 71 / 71 | 84.982 / 84.769% |
| Closest shape | 72.109 / 70.073% | 62.426 / 62.329% | 68 / 68 | 84.997 / 84.819% |
| Direct network prediction | 74.338 / 70.563% | 64.279 / 62.665% | 71 / 71 | 85.027 / 84.826% |
| Guided shape search | 73.947 / 71.732% | 63.871 / 63.671% | 71 / 70 | 85.022 / 84.843% |
| Body voting and fitting | 75.052 / 71.495% | 64.957 / 63.602% | 71 / 70 | 85.037 / 84.839% |
| Wider context with voting and fitting | 69.616 / 67.738% | 60.236 / 60.225% | 66 / 66 | 84.961 / 84.784% |
| Preserve background with voting and fitting | 70.799 / 68.818% | 60.914 / 60.834% | 67 / 67 | 84.979 / 84.801% |

All variants kept logical Dice at 85.166 / 85.016%, 78 of 91 logical hits and 7 / 2 healthy alarms. The wider context models use a larger field of view at lower resolution, so the comparison does not isolate the effect of background alone.

We kept the direct network prediction for follow-up because it improved both pooled and mean structural Dice while retaining the number of hits in both runs. It recovered 1,456 / 809 correct pixels and removed a net 464 / 2,014 incorrect pixels on damaged trays. On photo 000 it covered 225 / 237 of 534 missing pixels, up from 9 / 50. The unchanged hit total hides a tradeoff in seed 7. The detector gained photo 007 but lost photo 017. It still missed photo 015 entirely in seed 42. A fragment can look similar when turned through half a rotation.

These choices were informed by inspecting benchmark failures. The count and area screen, cut simulation, angular search and average outline remain engineered. The shared inspector is unchanged. This experiment still misses ten damaged trays per run and falls short of 85% structural Dice.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_fragment_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_fragment_results.txt) uses the [shape study score columns](SHARED_SITE_SOLIDITY.md#reproduction). Per-photo rows give the class, file stem, true area and pairs of predicted and correct pixel counts in summary order. The context and intact rows use the surrounding brightness signal with background erased or preserved, respectively. Their fitting variants and the body voting variants use 16 rotations. Two runs using separately regenerated contact predictions produced byte-identical reports.
