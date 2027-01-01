# Can the detector recognize the wrong mix of parts?

The [repeat detector](SHARED_OCCURRENCES.md) inferred a recurring group of four parts in healthy screw bags. A bag can still contain four parts when one type has replaced another. Counting the whole group misses that mistake.

## Learning identities from healthy sets

The [new model](normal_parts/shared_part_mix.py) sees a small grayscale crop around each detected center. It normalizes brightness and contrast, averages quarter turns and predicts a probability for each possible identity. The maximum number of identities equals the discovered number of parts. No nut or washer labels are supplied.

We train the network to make individual predictions different while keeping the summed probabilities for each identity consistent across healthy sets. We reuse the [inventory objective](SHARED_ROLES.md) with image crops in place of engineered radial measurements. The network can leave output channels unused. We accept an inventory only when at least two identities occur, every training set agrees and at least 90% of healthy validation sets agree.

Both seeds used two of the four available channels. Each predicted two parts of one type and two of the other in every training bag. The identity numbers changed between runs.

| Training sets | Agreement on training bags | Agreement on validation bags | Accepted |
|---|---:|---:|---|
| Intact, seed 42 | 96/96 | 58/60 | Yes |
| Intact, seed 7 | 96/96 | 59/60 | Yes |
| Shuffled, seed 42 | 96/96 | 60/60 | No |
| Shuffled, seed 7 | 90/96 | 54/60 | No |

Shuffling preserves the crops but destroys their original groupings. Both shuffled models learned a dominant inventory with only one identity. This explains why count agreement by itself is insufficient. The experiment supports learning from co-occurrence. It does not establish that each identity always matches a human category.

## From a count conflict to an outline

- **Prior** repeats the earlier fine scan. The evaluation checks the archived scores and hit counts before reporting new results.
- **Unguarded** adds a warning when the total looks normal but the predicted mix is wrong. It highlights the earlier search region around healthy centers.
- **Identity** adds a confidence check on those warnings. Every item must be classified at least as confidently as the least confident healthy training item.
- **Support** expands the search region for missing items to the enclosure inferred from healthy images. We average the training images, separate foreground and persistent edges using Otsu thresholds, then select the connected region containing the most detected centers and take its convex hull. This estimates a plausible area for an absent object.
- **Complete** also limits surplus outlines to the overrepresented identity. We threshold that group's median training crop to estimate its silhouette and apply the silhouette at each candidate center.

The image operations, confidence rule and acceptance criteria are designed choices. The inspector uses the same procedure on all five collections. Only screw bags passed the earlier repeat stability check. The experiment remains separate from the main hybrid inspector.

## Results on 341 screw bag photographs

Each pair shows seeds 42 and 7. A hit means at least one annotated pixel was highlighted. None of the five configurations flagged any of the 122 healthy test bags.

| Method | Logical Dice | Logical hits / 137 | Mean logical Dice per photo | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Prior | 28.604 / 28.563% | 25 / 24 | 11.585 / 11.236% | 1.402 / 1.429% | 27.474 / 27.747% |
| Unguarded | 62.245 / 62.242% | 49 / 48 | 24.754 / 24.405% | 1.277 / 1.282% | 58.683 / 59.198% |
| Identity | 61.158 / 60.004% | 48 / 46 | 24.203 / 23.308% | 1.402 / 1.429% | 59.207 / 58.610% |
| Support | 78.130 / 76.860% | 48 / 46 | 29.048 / 28.024% | 1.142 / 1.232% | 75.426 / 75.024% |
| Complete | 78.525 / 77.219% | 48 / 46 | 32.157 / 30.880% | 1.143 / 1.241% | 75.826 / 75.399% |

Identity checks recovered 23 and 22 logical photos. The larger search region improved the overlap without finding another photo. The confidence check gave up one and two logical hits relative to unguarded scoring, but avoided three additional broad warnings on physically damaged bags per run. A broad prediction can touch a damaged object while also covering almost the entire bag. This explains the very low structural Dice.

The complete method still misses 89 and 91 logical photos. It models one family of compact parts and has no corresponding inventory of elongated objects. Learning a second family without hand-coding its shape is a priority. The two runs use the same test photos and failures informed development. Performance on unfamiliar products is unproven.

## Reproduction

The [evaluation](normal_parts/shared_part_mix_report.py) checks stability from healthy examples in every collection. In the [report](shared_part_mix_results.txt) the first three fields are collection, seed and candidate count. Real and shuffled rows list the modal counts, training agreement, validation agreement and acceptance flag. Localization rows list method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per photo. Dice is in percent.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_part_mix_report verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
```
