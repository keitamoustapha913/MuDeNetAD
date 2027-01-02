# How much of a fragment lies beyond the colored tip?

The [color and context check](SHARED_CHROMA_CONTEXT.md) highlighted 186 of 1,870 damaged pixels on bottle 014 in the first run. The tip had a strong color. The rest blended into the liquid. Requiring every pixel in the outline to have an unusual color excluded much of the fragment.

## Learning to choose the outline

For each product, the new network trains on the **other four products**. For example, when inspecting bottles it has only practiced choosing outlines on breakfast boxes, screw bags, pushpins and splicing connectors. It still needs healthy bottle images for comparison and an initial warning from the existing inspector.

1. Work at half resolution. Around a color warning take a 64 by 64 crop. Compare the surroundings outside a central disk with the same area in 96 healthy photos. Average the three closest matches to estimate the undamaged background.
2. Measure the color difference from this background, including differences in brightness. Keep the original warning as an option. Grow six additional outlines by following connected pixels at different fractions of the median difference inside the warning.
3. Practice on 500 artificial fragments per source product. For each one, blend a tinted patch into a healthy photo and show only a portion of the inserted area. The known edit supplies an exact area for scoring each candidate. During training we sample 12 healthy references and exclude the original photo if sampled.
4. Predict each candidate’s Dice from 12 measurements of size, shape and differences inside and across the boundary. The network has two hidden layers of 48 and 24 units. It trains on 2,000 examples for 600 batches. The fixed comparison always picks the candidate index with the best average training Dice.
5. Restore the selected outline to the original evaluation grid, preserving every pixel of the initial warning. The check cannot create a new alarm or change an older nonempty prediction. If the crop crosses an image edge, it leaves the warning unchanged.

The color check, reference search, shape measurements and six growth levels remain hand-designed. The network learns the choice among those possibilities. No real defect labels enter the training objective.

## Does the choice transfer across products?

Each run uses one edit per healthy validation photo per exercise. There are 305 photos across five products. The tinted exercise uses the training style of edit. The shifted exercise uses irregular, roughly rectangular cutouts filled with displaced texture from another healthy image. Each starts with a known partial hint inside the edit. These exercises measure outline quality given a hint. They cannot establish whether the inspector will find the fragment in the first place.

| Exercise and seed | Initial hint | Fixed setting | Learned choice | Best available candidate |
|---|---:|---:|---:|---:|
| Tinted, 42 | 43.99% | 61.55% | 70.18% | 72.86% |
| Tinted, 7 | 41.30% | 60.52% | 68.68% | 71.90% |
| Shifted, 42 | 36.11% | 40.94% | 47.77% | 51.41% |
| Shifted, 7 | 33.78% | 40.07% | 46.67% | 51.34% |

Every photo has equal weight. The last column uses the known edit to choose a candidate after prediction. It estimates the limit of this candidate set. The learned choice beat the fixed setting in all 20 comparisons across five products, two exercises and two seeds. Results on shifted textures show that the candidate outlines themselves still miss much of the damage.

## What happened on real products?

Only the new color warnings on two bottles qualified for extension. The earlier inspector missed bottle 014 entirely in the second run, so there was no starting point in that case.

| Photo | Initial Dice | Fixed setting | Learned choice |
|---|---:|---:|---:|
| 014, seed 42 | 17.80% | 37.09% | 73.11% |
| 014, seed 7 | 0% | 0% | 0% |
| 024, both seeds | 52.72% | 78.56% | 65.78% |

On 014 the network recovered 1,202 of 1,870 damaged pixels in the first run, up from 186. On 024 it recovered 620 of 691, up from 257. However, the outline extended along the liquid surface and included 574 healthy pixels. The fixed rule only included 51 healthy pixels there. An exploratory run with larger hints during training did not change either selected real outline.

| Bottle metric, seeds 42 / 7 | Initial | Fixed | Learned |
|---|---:|---:|---:|
| Mean structural Dice per photo | 75.610 / 74.874% | 76.090 / 75.148% | 76.337 / 75.013% |
| Pooled structural Dice | 86.563 / 86.473% | 86.614 / 86.496% | 86.657 / 86.467% |
| Combined Dice | 86.852 / 86.318% | 86.859 / 86.321% | 86.864 / 86.317% |

The experimental inspector uses the learned choice because of its consistent gains across the simulated transfer exercises and improved mean overlap over the original outlines in both real runs. Pooled structural Dice fell by 0.006 percentage points in the second run. The fixed rule did better in that run. No detection counts changed. Development used feedback from benchmark failures. Neither the simulated comparisons nor two real examples establish blind generalization of the full system.

## Verification and reproduction

The [simulation report](shared_fragment_extent_challenge.txt) gives seed, product, exercise, fixed candidate index, number of edits and mean Dice for the four columns above. Candidate zero keeps the input. Index five uses 80% of the median difference.

[Run 42](shared_fragment_extent_42.txt) and [run 7](shared_fragment_extent_7.txt) give seed, product, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice for recomputed rows. We replayed saved masks from before and after the color check on four products and verified the starting scores. Pushpins had no added color warnings, so their real scores carried forward. Their simulated evaluation was run in full. A separate refit using the live prediction path matched every changed bottle mask. Recounting the original annotations and packed predictions confirmed the pooled structural scores.

To regenerate upstream masks too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_fragment_extent_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_fragment_extent_${seed}.txt" -
done
grep -hE '^[0-9]+ [^ ]+ (tinted|shifted) ' "$tmp/"{42,7}.log \
  | diff -u shared_fragment_extent_challenge.txt -
```
