# Can the detector learn which spatial scale matters?

The [spatial color check](SITE_CHROMA_FIELD.md) assigned equal weight to its three measurement scales. Replacing the warning with an area score from a network trained on synthetic color shifts reduced the number of misplaced patches detected on bottles. We tested whether matching the training task to the desired comparison would improve sensitivity.

## Paired training on normal images

Starting from the stable color regions, pick a destination in one healthy training photo and a second healthy photo as the donor. Make two versions of the same crop. One receives a square from the corresponding position in the donor. The other receives a square from a random position in that donor. Both have the same size, between 24 and 64 pixels wide in two-pixel steps.

The [ranking network](normal_parts/site_chroma_rank.py) learns three scale weights and a seven by seven spatial filter from 512 pairs. In each pair the loss favors a higher warning score at the center of the random copy. The network weights are positive and sum to one within each set. At initialization the network reproduces the equal-weight response inside the stable region. No defect masks, names or component coordinates enter the training batches.

We use the same boundary network, stable areas and healthy calibration procedure for each warning method. Each warning score has its own maximum over healthy training and validation images. In the fixed wide control the largest window receives all the scale weight and the neighborhood weights stay equal. We added this comparison after seeing that most learned weight went to the widest scale.

## Reproduction

Use the vision environment with the paths and thread settings from the [color experiment](SITE_CHROMA_FIELD.md#reproduction).

```bash
python -m normal_parts.site_chroma_rank_check "${roots[@]}"
python -m normal_parts.site_chroma_rank_check --wide "${roots[@]}"
python -m normal_parts.site_chroma_rank_check --sizes ~/Downloads/juice_bottle
```

The first two commands replay every empty inventory prediction. Each also tests same-location and random-location copies in healthy test photos. Each transfer line compares the equal-weight baseline with the selected method. The size experiment gives the equal, wide and learned methods in order. Each printed triple counts alarms, overlaps and mean Dice including misses.

## Real-photo replay

The trained ranking rule produced the same changes as the equal-weight check. It recovered box 038 at both seeds and box 012 at seed 7 with the same pixel counts. There was no additional healthy alarm. The method had no eligible region on pushpins. The training improvement on synthetic bottle patches does not establish improved localization of real damage.

## Random-location copies

Across 437 healthy test photos with eligible areas, the equal-weight rule overlapped 147 copied patches at either seed. The ranking network overlapped 162 at seed 42 and 168 at seed 7. Both methods stayed silent on all corresponding-position copies.

| Product | Copies | Equal weights, 42 / 7 | Ranked, 42 / 7 | Weight on 33-pixel scale, 42 / 7 |
|---|---:|---:|---:|---:|
| Juice bottle | 94 | 58 / 58 | 77 / 77 | 95.9% / 95.4% |
| Breakfast box | 102 | 67 / 67 | 68 / 68 | 96.6% / 97.7% |
| Screw bag | 122 | 1 / 1 | 1 / 2 | 83.8% / 97.4% |
| Splicing connectors | 119 | 21 / 21 | 16 / 21 | 98.3% / 98.0% |

A copied patch can contain visually interchangeable material. These artificial placements have no guarantee of being logically invalid. The procedure learns a weighting within a designed family of color features. It cannot infer arbitrary object relationships.

## Does training on smaller changes help?

The fixed 33-pixel control found 165 and 164 of 437 random 48-pixel placements. It explains most of the gain over equal weights. Neither it nor the trained ranking consistently won across seeds.

We repeated the bottle size test with training squares between 8 and 20 pixels using `python -m normal_parts.site_chroma_rank_check --small --sizes ~/Downloads/juice_bottle`. Each entry counts copied squares with at least one correct pixel out of 94 at seeds 42 and 7.

| Square width | Equal | Fixed wide | Ranked | Ranked on small copies |
|---|---:|---:|---:|---:|
| 12 | 0 / 0 | 0 / 0 | 0 / 0 | 7 / 7 |
| 24 | 9 / 9 | 6 / 6 | 14 / 14 | 25 / 25 |
| 48 | 58 / 58 | 73 / 73 | 77 / 77 | 41 / 41 |
| 72 | 66 / 66 | 81 / 81 | 83 / 82 | 61 / 60 |

Training on small edits found more small patches but lost many larger ones. It also raised two alarms per size and seed on same-position controls where the other methods raised none. These results do not justify replacing the current warning.

## Small-copy training on real photos

Running `python -m normal_parts.site_chroma_rank_check --small "${roots[@]}"` added four alarms on healthy photos in each replay relative to the inventory. They were bottles 061 and 074 and bags 013 and 114. This version lost the recovery of damaged box 038 in both runs. It retained box 012 at seed 7. Random 48-pixel placements had 77 and 83 overlaps out of 437. This is a regression relative to both equal and standard learned weights.

## Learning from the strongest healthy deviations

A random normal patch often has very little variation. At deployment the largest response anywhere in the stable region determines the alarm. This makes the most unusual healthy patches important during training.

The [contrast network](normal_parts/site_chroma_contrast.py) sees equal numbers of small and standard training pairs. Three convolution layers learn to score the center of a seven by seven patch using all three scales. Each moved patch should outscore both its corresponding-position copy and a second normal example. The second example is drawn either from random corresponding-position copies or from the peak healthy locations at each scale on each training image. Both configurations use the same calibration and outline procedure.

```bash
python -m normal_parts.site_chroma_rank_check --random "${roots[@]}"
python -m normal_parts.site_chroma_rank_check --contrast "${roots[@]}"
```

The two configurations differ in the source of the second normal example. The extreme samples come from unedited photos, so this comparison changes both selection and the presence of a copy boundary.

## Which missing defects can these scores reach?

We [checked the search areas](normal_parts/site_chroma_coverage.py) against the original masks after fitting on healthy boxes. Run the following from the repository root.

```bash
python -m normal_parts.site_chroma_coverage .artifacts/cross/breakfast_box site_chroma_field_counts.csv
```

Each row reports seed, photo, predicted area, annotated area and how many annotated pixels fall in each of two regions. The first is the stable color region where an alarm can start. The second is the union of the square crops around detected [moving components](SITE_MOVING_SURFACE.md). A final outline can extend outside the alarm region.

| Breakfast box audit | Seed 42 | Seed 7 |
|---|---:|---:|
| Complete misses after the learned outline | 11 | 12 |
| Misses with an empty prediction | 10 | 11 |
| Empty misses touching the stable region | 0 | 1 |
| Empty misses touching moving crops | 9 | 9 |
| Empty misses entirely inside moving crops | 7 | 6 |

The stable region covers 19.8% of the photo. At seed 7 only photo 043 among the empty misses has any annotated pixels there. In contrast, the movable crops contain every affected pixel in 049, 054, 061, 063, 066 and 074 at both seeds. In 045 and 056 the crops contain only 250 of 584 and 367 of 1,259 affected pixels. Enlarging the inspection area may help those two cases. For the six fully covered cases, the next experiment should test how a network distinguishes damaged surfaces from normal stems inside a detected component. This coverage audit uses test annotations to guide development.

## Results of training on extreme healthy examples

| Random 48-pixel placements with overlap | Random controls 42 / 7 | Extreme controls 42 / 7 |
|---|---:|---:|
| Bottles | 35 / 49 | 82 / 80 |
| Breakfast boxes | 55 / 61 | 49 / 59 |
| Bags | 1 / 0 | 0 / 0 |
| Connectors | 20 / 17 | 6 / 7 |
| **Total out of 437** | **111 / 127** | **137 / 146** |

The extreme controls helped on bottles but both totals remained below the equal-weight baseline of 147. Pushpins had no stable region.

Using `--contrast --sizes` on bottles, 12-pixel placements improved from zero with equal weights to 28 and 23 out of 94. At 24 pixels the gain was from 9 at both seeds to 52 and 46. Mean Dice including misses reached 20.39% and 18.17% for 12 pixels and 42.73% and 37.42% for 24 pixels. For each of these sizes, the extreme model raised one corresponding-position alarm at seed 42 and none at seed 7. The seed 42 size process ended before reporting the 72-pixel condition. The seed 7 rerun completed all four sizes.

On real photos, the random control retained the equal-weight recoveries but added three healthy alarms at seed 42 and none at seed 7. The extreme model lost box 038 at seed 42 and retained boxes 012 and 038 at seed 7. It flagged healthy box 084 in both runs and healthy bottle 031 at seed 42. Neither change improves the real-photo baseline. Both remain experiments.
