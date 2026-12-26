# Finding a damaged section within a component

On one connector the [whole-component check](ISLAND_APPEARANCE.md) marked 12,090 pixels for a single displaced lever. Comparing strips across the component reduced the warning to 2,056 pixels, of which 1,904 overlapped the 2,259 damaged pixels. The smaller warning still missed part of the lever.

## How it works

The same normal-image discovery check decides whether there are consistently separated parts. Only the connector data qualified. For each crop, we compare two predictions of a healthy appearance. One comes from the nearest healthy example and one from a neural network trained to reconstruct noisy examples. Both produce a 12 by 12 color image.

The [detector](normal_parts/island_detail.py) chooses an axis based on which direction shows more variation in expected color strength. Along that axis it measures how much of the expected color is missing in each strip. It compares adjacent pairs of strips with the largest response observed on healthy validation images. When a change spans at most half the crop, it projects a smaller rectangle back into the photograph. Broad changes can still mark a whole flipped component.

If the original component check fires, its nearest example determines the extent. To raise a new warning both comparisons must find a local change with two neighboring strips above half the peak. The two masks must have intersection over union above 50%. The final mask uses the nearest example. These are engineering choices made after examining benchmark errors.

## What helped?

Each pair shows seeds 42 / 7 for connectors. There were 85 damaged and 119 clean photographs.

| Method | Structural Dice | Mean per damaged image | Complete misses | Clean alarms |
|---|---:|---:|---:|---:|
| Whole component | 61.76 / 65.76% | 37.58 / 40.81% | 31 / 30 | 4 / 3 |
| Narrow existing alarms with nearest example | 65.27 / 69.56% | 40.55 / 43.78% | 31 / 30 | 4 / 3 |
| Allow nearest example alone to raise alarms | 65.70 / 70.20% | 42.69 / 42.99% | 28 / 31 | 9 / 8 |
| Require neural agreement | 66.85 / 72.61% | 44.94 / 45.57% | 26 / 30 | 4 / 4 |
| Also require adjacent strips | 66.94 / 71.69% | 45.01 / 45.88% | 26 / 29 | 4 / 3 |

The last rule gives up 0.92 percentage points of pooled structural Dice in seed 7 versus agreement alone. It avoids one extra false alarm and one complete miss. Connector logical Dice remained 93.93 / 94.01%. Combined Dice rose to 92.47 / 92.82%.

Across all five products the selected method reached 74.57 / 73.76% structural Dice and 89.87 / 89.64% combined Dice. Mean Dice per damaged image was 42.16 / 41.24%. The results combine separate stage evaluations on the development benchmark. Generalization remains untested.

## Reproduce

The [detail archive](normal_parts_island_detail_results.json.xz) covers all active products from the earlier five-product discovery pass. The report uses saved prior counts on the remaining four. It checks which whole-component predictions fired and compares the different policies. Counts cannot verify mask geometry. The overlap decision runs on actual masks during evaluation. Use `DetailInspector.learn(train, val, seed).predict(image)` for the integrated method.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m normal_parts.island_appearance_check "$out" --detail .artifacts/five/splicing_connectors
python -m normal_parts.island_detail_results "$out" | cmp - <(xz -dc normal_parts_island_detail_results.json.xz)
python -m normal_parts.island_detail_results
python -m unittest tests.test_island_detail tests.test_island_appearance
```

The selected report key is `supported`.

## Check integrated predictions against the stage comparisons

Each fit in the first loop shares a primary prediction across the peak, majority and whole-component policies. A separate integrated fit runs the detail policy on the product where component discovery succeeded. On inactive products the detail policy returns the majority prediction directly. The verifier checks the route and three counts per photograph for each policy, including clean photographs. Equal counts do not establish pixel-for-pixel equality.

Use fresh output directories for a new experiment. The first loop skips completed fits when resuming an interrupted evaluation.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
fits=$(mktemp -d)
details=$(mktemp -d)
for root in "${roots[@]}"; do
    python -m normal_parts.island_refit "$root" "$fits"
done
mkdir "$details/splicing_connectors"
for seed in 42 7; do
    python -m normal_parts.repeated_inspector_check "$seed" .artifacts/five/splicing_connectors "$details/splicing_connectors" --detail
done
python -m normal_parts.island_refit_results "$fits" --detail "$details" | xz > "$fits/checked.json.xz"
python -m normal_parts.island_refit_results "$fits/checked.json.xz"
```

## Fresh training check

Run `python -m normal_parts.island_refit_results` to verify the archived fits. For each of three policies, all 3,136 evaluations across five products and two seeds matched the expected route and per-image counts of annotated, overlapping and predicted pixels. The detail check also matched on 624 connector evaluations. Equal counts do not guarantee identical mask locations.
