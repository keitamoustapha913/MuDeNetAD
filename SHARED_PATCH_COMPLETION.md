# Completing a partial warning on a damaged surface

The [silhouette network](SHARED_CUT_SILHOUETTE.md) found a damaged patch on breakfast box 055, but traced only part of it. Imagine seeing the edge of a stain and trying to draw around the entire stain. Simply making the line thicker also covers healthy pixels. We tested whether nearby color and texture could guide the outline.

## How the network practices

We started with 288 automatically located items from 96 healthy photos. We added three irregular patches per item with shading, soft edges, color changes and noise. Each of the 864 exercises gives the network a rough circle around a random affected pixel. The circle can miss part of the patch or cover healthy surroundings. Because we made the patch, we know its outline without manually labeling damage.

The network studies a 32 by 32 window on an 80 by 80 item. It compares each pixel to the indicated color and to two blurred views of its surroundings. It also measures fine texture. We trained for 600 steps and averaged predictions across four rotations.

Earlier positive masks bypass this stage. When the cut detector finds a candidate, the texture and shape classifiers decide whether to accept it. Only a warning accepted by shape alone can expand. We keep every original pixel and only add predicted regions that overlap the warning.

## What changed on real products?

Only breakfast boxes qualified. The same one of 275 photos changed in each run. **No new defect was found.** Both runs preserved every earlier positive pixel. The effect on mean structural Dice over 90 damaged boxes was small.

| Outline on box 055 | Seed 42 Dice | Seed 7 Dice |
|---|---:|---:|
| Original | 43.38% | 44.62% |
| Expand by seven pixels | 56.57% | 59.14% |
| Learned, stricter cutoff of −1 | 55.01% | 47.71% |
| Learned, cutoff of −3 | 63.28% | 60.71% |

The final masks covered 454 and 425 of 678 damaged pixels, marking 757 and 722 pixels in total. Mean structural Dice rose from 64.599% to 64.820% and from 60.525% to 60.703%. The detector still missed 12 and 17 damaged boxes and flagged 1 and 3 of 102 healthy boxes.

## Does the choice hold up in simulation?

We edited 763 other crops from the remaining 255 healthy training photos. These crops were withheld from completion training. The patch exercise used the training generator with new randomness. Cuts and dents used separate generators. Every crop counts equally, including misses. Each pair shows seeds 42 and 7.

| Simulated damage | Original | Fixed expansion | Stricter network | Selected network |
|---|---:|---:|---:|---:|
| Cut | 63.956 / 66.601 | 63.910 / 66.573 | 63.956 / 66.604 | 63.954 / 66.610 |
| Dent | 47.260 / 56.982 | 46.541 / 56.427 | 47.267 / 56.997 | 47.112 / 56.841 |
| Patch | 34.168 / 37.957 | 31.555 / 34.838 | 35.872 / 39.760 | 34.877 / 38.789 |

All entries are mean Dice percentages. The stricter cutoff did better on simulated patches and dents. The selected network lost a little accuracy on dents in both runs. Every method flagged the same number of clean crops and reached the same number of edits in each comparison.

**This is a retrospective experiment.** We chose the warning type and cutoff after inspecting benchmark results, including photo 055. The two runs use the same photo. They show repeatability on one example and cannot establish that the wider outline will help on new products.

## Reproduction

We reused saved pre-cut predictions and cut network weights, then refit the texture, silhouette and completion networks. A separate replay using saved responses and prototype weights matched all 550 final box masks pixel for pixel. The other four products retained their archived scores after checking eligibility on healthy photos.

The [first](shared_patch_completion_42.txt) and [second](shared_patch_completion_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Prior precedes cut detection. Original includes the silhouette classifier. Dilate expands by four pixels scaled to the item width. Strict and joint use network scores above −1 and −3 respectively. The [simulation report](shared_patch_completion_challenge.txt) lists seed, exercise, method, crops, clean alarms, edited hits and mean Dice. The exercise called challenge uses cuts.

To also retrain the cut network and regenerate eligible prior predictions, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_patch_completion_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_patch_completion_${seed}.txt" -
done
grep -hE ' (challenge|dents|patches) ' "$tmp/"{42,7}.log \
  | diff -u shared_patch_completion_challenge.txt -
```
