# Do independent models agree about location?

The [material transfer experiment](CONTEXT_WEAVE_TRANSFER.md) changed 66 of 1,568 photographs and lost five pushpin detections. Area alone could not explain the failures. We compared three binary masks on each confirmed photo, using the existing five-product prediction and two proposed outlines from the material networks.

## Reconstructing the evidence

The [runner](context_weave_overlap.py) reuses the saved photo decisions for both pairs of coarse networks. The selected photos all have nonempty upstream masks, so none requires the empty-mask surface pass. It reads the saved completion masks, refits the inventory, shared boundary and conflict reviews and regenerates the original predictions on the selected photos. It also refits both fine material models using normal images and seeds 42 and 7 for the first pair and 13 and 29 for the second.

For each photo the runner checks the size and annotated overlap of all three masks against the previous reports. Matching totals alone cannot establish that the exact same pixels were marked in the older runs. The new comparison measures actual intersections on the regenerated masks. Each pixel has eight possible combinations of three binary votes. We store the number of pixels with each combination, and separately the annotated subset of each count. The [decision](context_weave_vote.py) uses only the first eight numbers. The annotated subset is reserved for evaluation.

## Spatial agreement

Two masks agree when their intersection covers strictly more than half of each mask. The rule is symmetric. Two empty masks do not qualify. We test agreement between the two new predictions, then require all three pairs to agree. When the check fails we retain the original mask. When it passes we compare replacement, majority voting, removing pixels rejected by both proposals and adding pixels supported by both. These comparisons use a hand-designed rule on the development benchmark.

## What the two networks agreed on

On pushpin photos 004, 020, 047, 059 and 074 the new models agreed with each other. Neither shared a single pixel with the original detection or the annotation. On 047 they marked 768 and 800 pixels, sharing 592 of those pixels, while the original covered 691 of 778 actual defect pixels. Independent training seeds did not prevent the same localization error.

| Decision | Physical overlaps / 432 | Pooled structural Dice | Mean structural Dice | Pushpin structural Dice |
|---|---:|---:|---:|---:|
| Original | 417 | 88.703% | 75.551% | 85.192% |
| Replace on photo confirmation | 412 | 86.686% | 70.740% | 63.432% |
| Require agreement of new masks | 412 | 87.268% | 71.445% | 63.432% |
| Require agreement of all three | 417 | 88.613% | 74.979% | 82.050% |
| All three, then majority vote | 417 | 88.650% | 75.105% | 82.250% |
| All three, then trim | 417 | 88.698% | 75.567% | 84.555% |
| All three, then extend | 417 | 88.655% | 75.090% | 82.880% |
| All three, then trim only if the union is smaller | 417 | 88.702% | 75.597% | 85.192% |

Requiring agreement with the original stopped all five lost detections. It still allowed 11 worse pushpin replacements. We therefore explored trimming only when both proposals were smaller, and a stricter alternative requiring their union to have fewer pixels than the original. This last rule keeps original pixels supported by either new model. It does not require the union to be a subset of the original.

The stricter alternative changed ten outlines. Six improved and four worsened. All ten lost some correct pixels. The small mean gain came from removing enough extra pixels to offset those losses on some photos. All 15 pooled targets still passed, with no change in healthy or logical predictions. No previously missed defect was recovered. Pooled structural Dice was slightly lower than the original, so the existing five-product detector stays unchanged. The optional SpatialReview exposes the stricter alternative for further study.

## Reproduction

Run in the vision environment with the existing completion archives and confirmed proposal records. Each process refits its own copy of the shared boundary network. The report verifies all three sets of pixel counts before evaluating the policies. Output columns after the method and product give changed, improved, worsened, fewer correct pixels, lost overlaps, physical overlaps, pooled and mean structural Dice, pooled logical Dice and combined Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_weave_overlap "$i" "${roots[@]}" | cmp - "context_weave_overlap_$i.txt" || exit 1
done
python -B -m context_weave_vote_report
python -B -m unittest tests.test_context_weave_vote tests.test_context_weave_transfer
```
