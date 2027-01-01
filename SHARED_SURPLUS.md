# Finding extra parts when objects touch

The [inventory network](SHARED_ROLES.md) needed a complete set of parts. It could only review 163 of 341 bag photos. When screws touch, their outlines can merge. A missing outline for a small round part could also prevent the network from checking lengths.

## Learning from healthy photographs

We sampled every third healthy training photo. Repeated contour measurements revealed two common lengths of about 114 and 165 pixels at the working resolution. In 96 of the 120 photos the detector found one of each. We require a strict majority for a single inventory containing every length group. No product name or expected count is supplied.

In 88 photos the contour measurements agreed closely enough to estimate endpoints for each length. We aligned and averaged those views, then searched for similar patches at different angles. A small convolutional network learned to distinguish close matches to the estimated locations, directions and lengths from other candidate patches. Only 261 of 22,528 patches met the positive criteria. Balanced sampling gives the rare positive examples enough weight during training. These estimates can contain errors.

## Inspecting a new photo

1. Estimate how much of the image looks like the recurring surface texture using the [texture network](SHARED_AMOUNT.md). Continue only above the highest healthy validation value.
2. Search for distinct parts with positive network scores. Stop after finding one more than the expected total. The detector can proceed even without a complete set of round parts.
3. Adjust the centers, angles and length assignments using the average shapes and contrast at the ends. Highlight all members of any length group with too many parts. There is no reliable way to tell which identical copy was added.

An accepted prediction replaces the earlier mask, even if it already marked part of the defect. Otherwise the [previous inspector](SHARED_ROLES.md) supplies the result. The search grid, overlap suppression, scoring thresholds and projection rules are engineered. This experiment handles one surplus part. It cannot establish that the same network will discover arbitrary inventories on unseen products.

## Results and comparison runs

Pairs show seeds 42 and 7 on the same 341 bag photos. All variants retain previous predictions wherever they abstain. The texture-only decision still uses the network ranking to choose which shapes to paint. The template control ranks by raw correlation instead.

| Decision and localization | Mean logical Dice | Pooled structural Dice | Healthy alarms out of 122 |
|---|---:|---:|---:|
| Previous inspector | 77.093 / 77.319% | 85.455 / 85.176% | 1 / 3 |
| High texture with template ranking | 77.938 / 78.407% | 82.705 / 78.513% | 1 / 3 |
| High texture without a confidence threshold | 79.139 / 79.974% | 82.711 / 79.859% | 1 / 3 |
| Confident candidates without texture check | 77.852 / 76.590% | 60.627 / 60.719% | 10 / 12 |
| Both checks without position adjustment | 78.618 / 79.220% | 85.455 / 85.176% | 1 / 3 |
| Both checks with adjustment | **79.139 / 79.974%** | **85.455 / 85.176%** | **1 / 3** |

The detector alone added nine healthy alarms per run. Texture alone allowed the new masks to overwrite useful damage predictions. Together the checks changed six / eight logical photos and improved Dice on each. Photos 042, 046, 052, 059, 060 and 064 changed in both runs. Seed 7 also changed 050 and 062. Only 060 had qualified for the earlier complete inventory review. Logical misses fell from six to four and from three to two. All healthy and physical damage counts stayed unchanged.

Across all five products the [updated scores](FIVE_PRODUCT_PROGRESS.md) combine fresh surplus predictions with archived counts from the previous inspector. We used benchmark failures during development. These two runs measure repeatability on the development benchmark. A blind test is still needed.

## Reproduce

Run from the repository root with the five data directories substituted below. The first command reads the archives. The loop regenerates them, then checks eligibility on all five collections and refits the new stage to compare candidate areas and overlap counts. The optional live runner also refits the earlier stages.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_surplus_report
for seed in 42 7; do
  python -B -m normal_parts.shared_surplus_report /data/screw_bag "$seed"
  python -B -m normal_parts.shared_surplus_check "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m normal_parts.shared_surplus_live /data/screw_bag 42
```
