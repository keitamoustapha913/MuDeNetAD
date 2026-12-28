# Which edges remain after accounting for the expected parts?

An extra object can resemble a normal one. After the [outline experiment](SITE_RADIAL_SCALE.md), both shared inventory runs missed a pair of extra metal pieces covering 4,985 annotated pixels on bag 068. We tested the [earlier texture idea](MOBILE_RESIDUE.md) using the current inventory's own span and compact part predictions.

## How the check learns

The optional `--edges` check projects the inventory's learned span templates into healthy photos. These projections provide provisional pixel labels for a neural network that recognizes elongated parts from brightness and local detail. For a new photo, remove the network's predicted parts and the high-confidence compact candidates from the edge search. The largest connected group of remaining strong edges must exceed the maximum on healthy validation images. Fill its convex hull only when the incoming warning is empty.

Two problems made this unreliable at first.

* On healthy validation photo 023 the largest unexplained group at seed 42 lay in a 12 by 174 pixel strip near the printed markings. Searching the entire estimated support set the validation limit to 1,243 edge pixels at seed 42 and 3,730 at seed 7. The two runs recovered only one and zero complete misses.
* Moving inward by four learned compact radii lowered the limits to 268 and 737. On photo 033 at seed 7 a normal compact part had a low detector score. Its edges dominated calibration. When the expected count falls short, we now also exclude the strongest [edge vote](SITE_ARC_GAP.md#looking-beyond-the-original-candidates) above the existing search limit. This check uses vote strength alone to suppress potential false positives. It does not declare a gap. The limits became 268 and 211.

We compared inward margins of one through five radii, central position quantiles and frequently textured locations. Three radii with the vote correction also recovered eight cases at seed 7 but added an alarm on a healthy bag. We selected four after reviewing these results. The support margin, texture thresholds, contour grouping and fallback policy are engineered. Both runs use the same test photos.

## Paired replay

We trained both texture networks on healthy photos and replayed all 341 incoming masks in memory. All revised masks came from previously empty predictions on damaged photos.

| Seed | Search | Structural Dice | Mean per damaged photo | Complete misses / 82 |
|---|---|---:|---:|---:|
| 42 | No edge search | 50.139% | 42.226% | 27 |
| 42 | Full support | 51.762% | 43.169% | 26 |
| 42 | Inward margin | 55.346% | 50.208% | 18 |
| 42 | Margin and vote correction | 55.346% | 50.208% | 18 |
| 7 | No edge search | 50.918% | 40.885% | 26 |
| 7 | Full support | 50.918% | 40.885% | 26 |
| 7 | Inward margin | 54.833% | 44.691% | 22 |
| 7 | Margin and vote correction | 56.882% | 48.564% | 18 |

On 068 the two runs covered 4,046 and 4,879 annotated pixels in masks of 6,685 and 7,094 pixels. Logical Dice stayed at 88.882% and 90.220% with 10 and 5 healthy alarms. Combined Dice reached 88.244% and 89.567%. Several large errors remain, including 075 where the incoming warning already covers an unrelated part. The fallback cannot replace that warning.

## Reproduction

```bash
python -m unittest tests.test_site_inventory_edges tests.test_site_inventory_outline
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --fragment --interior --bare-ends --arc-search --radial-scale direct --outline stat --edges
```

Omit `--edges` for the preceding detector. For the uncorrected controls keep the same network, disable candidate recovery by setting its radii to None, use the full support or the four-radius interior and recalibrate the maximum with the new region.
