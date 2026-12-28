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

## A faint extra opening

The edge fallback could not correct the warning on 075. It covered 1,536 pixels of a nearby screw without overlapping the 9,439 annotated pixels. The extra part had an opening like those in healthy components but its edges were faint. We tested normalized correlation and a lower-contrast gradient search. Correlation at the original scale scored 0.507 on 075, below the validation maximum of 0.52 in the first exploratory run.

The optional `--faint-opening` check smooths brightness, lowers the minimum gradient magnitude to 22 and gives each qualifying edge equal weight. It votes for centers at four radii beginning at the outer radius of the learned normal band. It excludes the expected number of highest-ranked compact parts. Only the strongest peak above the validation maximum qualifies. The maximum was 5.67 in both starts and the peak on 075 was 6.93.

A healthy photo scored even higher at a curved shadow. To reject partial edges, measure the fraction of directions in which brightness rises by more than ten levels across the opening. Use the first percentile of this fraction on healthy training candidates at their learned inner radius. Both runs required 95.62% coverage. All directions passed on 075. Only 73.44% passed on the strongest healthy test example.

We compared the [previously tested radial outline methods](SITE_RADIAL_SCALE.md). Leave the incoming warning unchanged if the proposed mask is empty or intersects it. Otherwise replace the prior with the new outline. This assumes a single defect explains the photo and can suppress an unrelated valid warning.

| Seed | Method | Structural Dice | Mean per damaged photo | Complete misses / 82 | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Incoming | 55.346% | 50.208% | 18 | 88.244% |
| 42 | Direct | 57.256% | 50.896% | 17 | 88.240% |
| 42 | Learned | 58.332% | 51.105% | 17 | 88.293% |
| 7 | Incoming | 56.882% | 48.564% | 18 | 89.567% |
| 7 | Direct | 58.699% | 49.252% | 17 | 89.562% |
| 7 | Learned | 60.032% | 49.513% | 17 | 89.618% |

These paired replays refitted the check on healthy images and evaluated all 341 incoming masks in memory. Only 075 changed in each run. Direct thresholding covered 9,003 annotated pixels in a 22,468 pixel warning. The network covered 7,279 annotated pixels with 10,352 and 9,268 predicted respectively. It reduced excess area at the cost of lower recall. Logical and healthy masks were unchanged. This is one retrospective example shared by both seeds. The earlier scale experiment favored direct thresholding on different defects.

Append `--faint-opening learned` or `--faint-opening direct` to the inventory command above. Run `python -m unittest tests.test_site_faint_opening` to check exclusion, coverage and preservation of overlapping masks.

## Fresh verification of both bag checks

A new fit from the original photos reproduced the outline, edge and learned opening scores for both seeds. The three stages were applied to the same 341 photos in order. With the last stage enabled, structural Dice was 58.332% and 60.032%, with 17 misses in 82 damaged photos for both seeds. The healthy alarms remained 10 and 5 out of 122. The two runs still fall short of the 85% structural target.
