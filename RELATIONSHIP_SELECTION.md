# Learning which parts predict one another

The color relationship detector previously considered only links between a local part and the surrounding scene. Each side had to explain more than half of the variation in the other. That rule misses a useful relationship when an unrelated color changes more than the color that signals compatibility. It also excludes two parts whose colors agree with each other while the background stays constant.

## What changed

The existing network predicts a color histogram for every target from each source separately. We now test every unordered pair of discovered regions, including the surrounding scene. The selector uses only normal training and validation images.

1. Each direction must predict the other side better than its average training appearance.
2. On validation examples, compare the true pairing with 255 random assignments of the second region. The true pairing must have lower mean prediction error in both directions than every shuffle.
3. For each assignment, find the largest prediction error in each direction. Count how many possible exchanges exceed both limits. The true pairing must expose more conflicts than every shuffle.
4. Every validation example on each side must participate in at least one such conflict. This prevents a few outliers from dominating the count. It may also exclude valid relationships with interchangeable or ambiguous parts.

At inspection time both appearances must be individually plausible and both predictions must disagree with the observation. For two local parts, we highlight both endpoints separately. This expresses a violation between them. The image may give no evidence of which endpoint was changed. A part paired with the scene retains the previous spatial support calculation.

The proposal method, histogram bins, number of shuffles, decision criteria and drawing of the outlines are engineered. The shuffle comparison is a selection heuristic. It is not a statistical guarantee across multiple relationships.

## Tests with known relationships

The descriptor experiment uses 360 normal training examples, 60 for calibration and 180 separate test examples. One of three identities determines a color bin on each linked side. The rest of the histogram mass is assigned independently to a nuisance color. An unrelated third region acts as a decoy. For a conflict we change the first region's identity while preserving its nuisance color.

| Link and signal fraction | Previous conflicts found out of 180 | New conflicts found out of 180 |
|---|---:|---:|
| Local to scene, 25% or 40% | 0 | 180 |
| Local to scene, 60% | 180 | 180 |
| Local to local, 25%, 40% or 60% | 0 | 180 |

The table shows each individual condition at both seeds, 42 and 7. Both selectors gave one warning on the original 180 examples of the 60% local-to-scene condition at seed 7. Other linked conditions had zero original warnings. When the partner identities were independent, neither method selected a link. The descriptor tests bypass image segmentation.

## Learning directly from generated images

Each image contains two colored discs moving independently. They always have the same color in the 160 training and 60 validation photos. A test set contains 60 matches and 60 mismatches. Both discs are annotated for a mismatch. Only the image generator and scorer know the positions, colors and expected count. The detector first learns the landmarks from pixels. We also rotate all images 90 degrees and retrain from scratch on the rotated collection.

| Orientation | Seed | Discovered parts | Healthy warnings | Mismatches localized | Mean Dice on mismatches |
|---|---:|---:|---:|---:|---:|
| Horizontal | 42 | 2 | 0/60 | 60/60 | 94.10% |
| Horizontal | 7 | 2 | 0/60 | 60/60 | 94.03% |
| Vertical | 42 | 2 | 0/60 | 60/60 | 94.16% |
| Vertical | 7 | 2 | 0/60 | 60/60 | 94.05% |

The previous selector found no relationship and missed every mismatch. In the first peer experiment, calibrating errors in a batch and processing one image at a time caused 25 / 15 healthy warnings. Floating-point differences near the calibration maximum were enough to cross the strict comparison. Computing the validation errors one photo at a time eliminated these warnings. The background and component shapes in this experiment are simple, and the two orientations use the same examples.

## Real photographs

Using every link that passed the shuffle checks produced three healthy warnings on juice bottles at seed 42. On connectors it highlighted parts of two logical defects at both seeds, but also made an entirely misplaced structural prediction at seed 42. These retrospective observations motivated the fourth requirement.

Only the bottle relationship passed all checks. At seeds 42 and 7, all 54 validation examples on both sides had an incompatible exchange. The respective conflict counts were 1,472 and 1,754. The most permissive shuffled counts were 1 and 16. The detector selected the same relationship even though its local index changed between seeds.

We refitted the landmark and histogram networks for all five products at both seeds. The isolated stage reproduced the archived true, overlapping and predicted pixel counts from `normal_parts_role_histogram_pairs_results.json` for every warning (14 and 13 on bottles). The other four collections selected no link. This experiment supplies no evidence of higher five-product Dice. Independent testing on unfamiliar real products remains necessary.

## Reproduction

Use the five roots and environment in [the live detector notes](LIVE_INVENTORY.md). The first command checks descriptor exchanges, the second learns landmarks from generated images and the third fits the isolated detector on the real collections.

```bash
for seed in 42 7
do
    python -m normal_parts.relationship_selection_check "$seed"
    python -m normal_parts.relationship_selection_check "$seed" --simulated-images
    python -m normal_parts.relationship_selection_check "$seed" "${roots[@]}"
done
```

The five control entries for each pair give its conflict count, largest shuffled count, number of shuffles tying or beating the forward error, the same count in reverse and the number of unrepresented endpoints. The photo audit compares the previous and new link choices using the same single-image calibration. Each mask record gives annotated, overlapping and predicted pixels.
