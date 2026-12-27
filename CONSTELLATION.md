# Learning where repeated objects belong

Pushpins accounted for 36 of 37 and 41 of 44 false alarms on good photos in the [previous standalone experiment](LEARNED_SPREAD.md). Most of these alarms reported a surplus. A global quantity alone also cannot explain which compartment is empty when another has two objects.

## Discovery from normal photos

For every collection we threshold color intensity (maximum minus minimum channel) with Otsu's method and count connected regions at least roughly a third as large as the largest. We require a repeated count of two or more in at least 90% of training photos. Only pushpins qualified. The algorithm inferred 15 positions without a product name, grid dimensions or supplied coordinates.

We match the unordered centers across photos by minimizing total distance. The first attempt used the average position as the center. One normal validation photo then appeared to have an empty compartment beside an overfilled one. The pins often settled toward one edge. Using the midpoint between observed extremes fixed this assignment in both runs. Repeating discovery on the training photos rotated by 90 degrees recovered all 15 centers within 0.001 pixel after reversing the rotation. This checks discovery only.

For each position we measure total colored area, largest colored region and region count. The existing occupancy network learns from simulated removals and additions. The joint variant also changes all slots together in half of each training batch. Both networks must leave every normal validation photo clear. Missing items highlight the expected compartment. Surpluses highlight the observed colored regions. When all slots look normal, we keep the earlier missing-detail check. The spatial matching, color extraction and mask rules are engineered.

## Pushpin results

| Logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous standalone model | 42.01% | 42.14% |
| Independent changes, whole compartment for surplus | 69.70% | 67.12% |
| Independent changes, observed surplus pixels | 88.44% | 89.24% |
| Joint training, observed surplus pixels | 89.96% | 90.00% |
| Simple area thresholds, observed surplus pixels | 90.06% | 90.00% |

The area control flags below half or above 1.5 times the median normal area. The experiment supports learning spatial assignments and choosing appropriate outlines. It does not demonstrate a neural advantage over this control.

Joint training eliminated all alarms on 138 good pushpin images in both runs. Logical misses fell from 19 to 4 and 24 to 7. Mean logical Dice per photo reached 79.71% and 78.46%. Physical damage remains poorly localized. Structural misses changed from 64 to 73 and 70 to 68 out of 81. A broad previous warning could overlap a small defect by accident.

## Standalone results across 1,568 photos

| Seed | Logical Dice | Structural Dice | Combined Dice | Good-photo alarms | Logical misses |
|---|---:|---:|---:|---:|---:|
| 42 before | 52.32% | 4.23% | 46.76% | 37 | 282 |
| 42 joint | 57.84% | 8.64% | 54.52% | 1 | 267 |
| 7 before | 54.65% | 5.63% | 49.32% | 44 | 287 |
| 7 joint | 60.57% | 7.74% | 55.59% | 3 | 270 |

The new stage ran on all five normal collections. Earlier predictions and fallback detail counts were replayed. Only pushpin predictions changed. The benchmark informed development. The main hybrid results are separate.

## Reproduction

The first command reads saved counts. The remaining commands refit the new stage and regenerate the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.constellation_results
python -m unittest tests.test_constellation tests.test_contact_occupancy
out=$(mktemp -d)
for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins} ~/Downloads/juice_bottle
do
  python -m normal_parts.constellation_check "$root" "$out"
done
python -m normal_parts.constellation_results "$out"
```
