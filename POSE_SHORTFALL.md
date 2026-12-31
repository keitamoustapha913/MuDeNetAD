# Where should the detector look when a mobile part is missing?

Logical screw bag 085 had one visible screw. The earlier detector left the photo blank in both runs. Its missing-part annotation covers 140,525 pixels, over 50 times the area marked on bag 036. We investigated 085 first because it was a complete miss in both runs and because a large empty area can mean a missing part even when the visible components look normal.

## Learning the normal count and search area

The existing [pose classifier](normal_parts/pose_inventory.py) searched for extra parts. It learns from stable normal outlines, then recognizes candidate parts at different orientations. The classifier can recover parts even when touching objects merge their outlines. We reused its candidate lists to ask a second question. How many separate parts can the detector reliably find on a healthy product?

The [shortfall check](normal_parts/pose_shortfall.py) uses every third sorted healthy training image and all healthy validation images. Of the five datasets only screw bags passed the existing discovery requirements. The pose stage needs two recurring lengths and a typical inventory containing one of each. It examines up to three distinct proposals. These constraints limit transfer to other product layouts.

For each model we record the lowest observed count across 120 training and 60 validation photos. Both learned a lower limit of two. At inference we require both models to fall below their limits. An earlier nonempty prediction always takes priority. No category name or manually supplied product coordinates enter the decision.

A missing screw could have been anywhere inside the bag. For each network we collect the endpoints of the usual number of highest-ranked parts on each training photo. We compare three ways of estimating the possible area.

1. Enclose the endpoints in their convex hull and expand it by the estimated part width.
2. Fit a minimum-area rectangle around the endpoints and expand by the same width.
3. Split brightness inside that rectangle into two groups using Otsu's method. Keep the larger group to avoid highlighting much of the material already present.

The region estimates where the missing part could have been. It does not infer a unique location for an absent object. The rectangle and the assumption that most pixels inside it belong to the background are engineered choices.

## Results

The starting point includes both optional [surface checks](SHARED_SURFACE_TRANSFER.md#what-does-the-network-know-before-its-final-decision). The [recount](normal_parts/pose_shortfall_results.py) uses the earlier fixed surface limit, whose per-photo overlap and area matched the [healthy reference alternative](HEALTHY_SURFACE_LIMITS.md). Pairs show seeds 42 and 7. Both models vote on each shortfall and the selected seed draws the outline. These are paired choices of outline on the same benchmark.

| Screw bag method | Logical photos located out of 137 | Mean logical Dice (%) | Pooled logical Dice (%) | Pooled structural Dice (%) | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Previous | 131 / 130 | 83.68 / 81.44 | 90.95 / 88.95 | 85.19 / 85.52 | 0 / 0 |
| Single vote with brightness filter | 132 / 132 | 84.35 / 82.77 | 91.05 / 90.03 | 59.50 / 61.99 | 1 / 1 |
| Agreement with convex hull | 132 / 132 | 84.30 / 82.67 | 91.70 / 90.45 | 85.19 / 85.52 | 0 / 0 |
| Agreement with rectangle | 132 / 132 | 84.34 / 82.74 | 91.79 / 90.62 | 85.19 / 85.52 | 0 / 0 |
| Agreement with brightness filter | 132 / 132 | 84.35 / 82.77 | 91.82 / 90.69 | 85.19 / 85.52 | 0 / 0 |

The first network alone incorrectly flagged healthy bag 066 and the second flagged 014. One large incorrect region substantially lowered structural Dice because healthy false positives enter the denominator. The models agreed on eight logical bags and one physically damaged bag. Earlier masks protected all but one / two of those nine photos. In particular, applying the shortfall detector alone to damaged bag 024 would have incorrectly highlighted much of the bag. Agreement alone cannot distinguish severe damage from absence.

| Changed photo | Outline seed | Annotated pixels | Predicted pixels | Overlap | Dice (%) |
|---|---:|---:|---:|---:|---:|
| 085 | 42 | 140,525 | 132,746 | 125,787 | 92.06 |
| 085 | 7 | 140,525 | 129,761 | 123,008 | 91.02 |
| 081 | 7 | 144,672 | 130,646 | 124,494 | 90.44 |

The earlier prediction on 081 at seed 42 stayed intact. Across five products, pooled logical Dice increased from 91.42 / 90.67% to 91.72 / 91.26%. The detector touched 553 / 552 of 561 logical cases. Mean logical Dice per photo rose from 85.10 / 84.61% to 85.27 / 84.93%. Combined pooled Dice reached 91.28 / 90.87%. Structural predictions stayed unchanged and no healthy product triggered an alarm. All 15 pooled thresholds passed.

We inspected benchmark errors to choose the problem and compare outlines. These are retrospective measurements. Five logical bags still had zero overlap in each run, including cases with two visible but incorrectly sized screws.

## Reproduction

The live function `normal_parts.pose_shortfall.inspector(root, seed)` fits on healthy examples and returns a function accepting an image and a previous Boolean mask. The [archive](normal_parts_pose_shortfall_results.json) contains both counts for every eligible photo and overlap measurements for every proposed outline. A null product entry means the discovery step abstained.

Run the following in the vision environment. The first command after setting the roots repeats the pose stage from disk. Earlier stages are replayed from their saved counts.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.pose_shortfall "${roots[@]}" | cmp - normal_parts_pose_shortfall_results.json
python -B -m normal_parts.pose_shortfall_results "${roots[@]}"
python -B -m unittest tests.test_pose_shortfall tests.test_pose_inventory tests.test_edge_embedding tests.test_edge_reference
```
