# What did the surface selector leave out?

The [learned depth search](REGION_DEPTH.md) ranked recurring regions by how well a classifier recognized simulated damage. The fruit compartment won. That left out another recurring region containing cereal, dried fruit and nuts. A thin strand across cereal and an unexpected food piece there both had clear texture signals.

We fit a pair of neural density models to every remaining region when the normal-image selector finds a winner. Each model sees color and texture measurements from every third healthy training photo. We average scores over 11 by 11 grid positions and divide by the highest response for that model on healthy validation images. Both models must exceed one at the same location. The strongest joint response supplies a rough outline. No product names or supplied compartment coordinates enter this selection.

## Why the outline matters

Averaging makes a thin strand look wide. On breakfast box 023 the rough mask covered 5,148 pixels for a 1,032-pixel annotation. We estimated a smoothed three-dimensional color histogram from the same normal region. We score each pixel by the negative log of its color count, adding one count per training image used in the histogram. This limits the influence of extremely rare colors. We split these scores using Otsu's method within 24 pixels of the rough outline and keep the connected region with the largest overlap with it.

| Damaged box | Texture only | Color with near-zero floor | Color with one count per image |
|---|---:|---:|---:|
| 012 | 83.25% | 36.92% | 88.91% |
| 023 | 31.84% | 92.65% | 90.85% |
| 041 | 48.38% | 71.42% | 81.78% |

On 012, extreme red pixels dominated the first color outline. Raising the floor recovered more of the object. The same change made the strand on 023 slightly wider. Its final outline covers 998 true pixels out of 1,165 predicted. On 041 it covers 2,671 true pixels out of 2,829 predicted, leaving 1,032 annotated pixels uncovered.

## Comparing the alternatives

The earlier [transferred outline stage](ROUGH_REFINEMENT.md) supplies the incoming masks. The table shows seeds 42 / 7 for the standalone pipeline on 90 damaged breakfast boxes.

| Method | Mean structural Dice per photo | Pooled structural Dice |
|---|---:|---:|
| Previous | 50.09 / 50.08% | 87.61 / 87.65% |
| Only fill empty predictions | 52.01 / 50.99% | 87.74 / 87.75% |
| Local texture outline | 50.22 / 49.57% | 87.45 / 87.49% |
| Local color with near-zero floor | 52.90 / 52.26% | 87.84 / 87.89% |
| Local color with one count per image | 53.68 / 53.03% | 87.90 / 87.94% |

Replacing every warning with a local outline reduced pooled logical Dice on breakfast boxes to 76.51 / 76.60%. A small local mask can cover only a fraction of a misplaced compartment. We keep the previous prediction when its area exceeds twice the larger of the rough and refined areas. This preserved all logical results. The new stage changed nine structural predictions in each run, including two / one previous complete misses.

We also tested allowing regions where there was no winner. That control flagged five healthy products, including two bottles, two screw bags and connector 071. It also spoiled some accurate pushpin predictions. We retained the requirement for competing surfaces. Only breakfast boxes qualified. The selection, area rule and histogram settings reflect benchmark feedback. The two runs share the new models and previous counts are replayed. The [five-product results](FIVE_PRODUCT_PROGRESS.md) are retrospective.

## Reproduce in the vision environment

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.remaining_regions "${roots[@]}" | cmp - normal_parts_remaining_regions_results.json
python -B -m normal_parts.remaining_regions --include-single "${roots[@]}" | cmp - normal_parts_remaining_regions_control.json
python -B -m normal_parts.remaining_regions_results "${roots[@]}"
```

For inference fit `normal_parts.remaining_regions.inspector(root)` once per product. Pass it the image and the boolean mask from the transferred outline stage.
