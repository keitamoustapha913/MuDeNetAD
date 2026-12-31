# Do high scores land on real damage?

The first [fine detector](FINE_CONTEXT.md) sharpened some outlines but missed most physical defects. We investigated two explanations. The model may give high scores to ordinary texture, and the maximum healthy validation score may suppress real defects.

## Penalizing convincing false positives during training

We kept the training crops, synthetic defects, initialization, optimizer and number of updates the same. Both versions make an additional pass over the unmodified training crops. One adds a penalty on four uniformly sampled locations per crop, sampled with replacement. The other adds the same penalty on the four locations that most resemble damage. Both use a weight of 0.1. The uniform sampler preserves the random sequence for subsequent training crops. Both calibrate on the strongest response across healthy validation photos.

The table reports mean structural Dice over damaged photographs, giving every photo equal weight. Each pair shows seeds 42 and 7.

| Product | Uniform locations | Highest scoring locations |
|---|---:|---:|
| Breakfast box | 1.51 / 0.78 | 4.48 / 3.18 |
| Screw bag | 3.94 / 3.51 | 5.08 / 4.81 |
| Pushpins | 10.76 / 8.47 | 12.52 / 13.89 |
| Splicing connectors | 2.56 / 0.26 | 8.64 / 0.45 |
| Juice bottle | 3.76 / 2.48 | 21.33 / 18.20 |
| All damaged photos | 4.40 / 3.01 | 10.59 / 8.23 |

Mean structural Dice improved in all ten paired comparisons. Pooled structural Dice over all products rose from 3.36 / 2.00% to 9.08 / 7.98%. Pooled scores varied by product. Seed 42 screw bags fell from 10.19% to 8.61%. Across the 432 damaged photographs, overlap rose from 32 / 27 to 68 / 63. Healthy alarms fell from 22 / 16 to 16 / 13 overall, although they increased on breakfast boxes in both runs.

The hard example model found no additional damaged photographs when restricted to cases where the baseline predicted nothing. The uniform control added one misplaced alert on connector 044 in the second run. Neither method was added to the integrated inspector. The two fits use the same test images. Development used feedback from previous benchmark results.

## Is threshold selection enough?

We independently refitted the original fine detector without the additional healthy loss. For each defective image we allowed an oracle to pick the best possible threshold on the raw score map using the annotation itself. All equal scores must be included together. We counted exact pixels in partial edge tiles. The peak check takes the first maximum in row order and requires at least one annotated pixel in that tile.

| Split | Photos | Highest scoring tile touched defect | Mean best threshold Dice |
|---|---:|---:|---:|
| Structural | 432 | 101 / 102 | 22.25 / 22.41% |
| Logical | 561 | 239 / 237 | 44.15 / 43.75% |
| Synthetic changes | 261 | 67 / 61 | 21.20 / 22.55% |

The synthetic check places one random change on each full healthy validation grid, dropping empty targets. Its annotations are at tile resolution. The industrial scores use the actual pixel annotations. The oracle applies only to direct thresholding of this original model. It does not bound connected region growth, other training objectives or the integrated detector. No oracle threshold enters inference.

Even with much finer output, the network often assigns higher scores to healthy texture than to the defect. The synthetic result suggests a mismatch even within the training simulator. During training almost every small crop receives an edit. On full photographs the same size edit occupies only a small fraction of the scene. The next experiment should compare the same edits on crops and whole images, separating local recognition from the effect of many competing background locations.

## Reproduction

Use the five product directories in the vision environment. The first two commands emit the raw JSON lines stored in the compressed reports and in [fine_ranking.txt](fine_ranking.txt).

```bash
for seed in 42 7
do
    python -B -m fine_negative_check "$seed" "${roots[@]}"
done
python -B -m fine_ranking "${roots[@]}"
python -B -m fine_context_audit five_fresh_42.txt paired_fresh_7.txt fine_negative_42.txt.xz fine_negative_7.txt.xz
python -B -m unittest tests.test_fine_ranking tests.test_fine_context tests.test_zone_capacity
```
