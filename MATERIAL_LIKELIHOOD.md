# Do normal surroundings explain missed defects?

An [outline network](BOUNDARY_WINDOW.md) cannot recover an absent warning. We investigated 18 physical defects for which at least one of two [earlier inspector runs](PAIRED_LIVE.md) returned an empty mask and all 575 healthy test images. The 18 are the union across runs, so they differ from the zero-overlap cases for a single run. They exclude a misplaced but nonempty bottle warning. This is a retrospective second inspection of difficult cases, separate from the five-product benchmark.

## What the network learns

A stem, intact skin and a damaged spot can all occupy the same image location. The [network](material_likelihood.py) predicts eight plausible distributions of brightness, color differences and texture at the center. Each has a learned probability, six means and six spreads. These distributions need not correspond to named parts. The training loss is the negative log likelihood of the real center under the mixture, up to a constant. We use only healthy images. No synthetic defects are required.

We reuse the [disjoint neighborhoods](TEXTURE_RELATION.md) at a working width or height of 320 pixels. The center is nine pixels wide, with surrounding rings extending to widths 27 and 57. The network predicts from normalized coordinates and the two rings. The control receives the same coordinates and zeros for ring inputs. Both see the same 1,024 random sites per training photo on the same 96 photos in each collection. We train separate weights with the same algorithm for all five products.

We smooth surprise over three by three sites, form connected regions above the 99.5th percentile of healthy validation sites and sum the excess within each region. The strongest region must beat the largest healthy validation sum. The [checker](material_likelihood_check.py) saves that proposal even when rejected. The [report](material_likelihood_report.py) counts how many healthy test images in the same category score at least as high. These test ranks are diagnostics only.

## First choice before and after the alarm threshold

| Inputs | Seed | First choice touches damage out of 18 | Correct alarms | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Position | 42 | 2 | 0 | 14 |
| Position | 7 | 2 | 1 | 19 |
| Position and rings | 42 | 3 | 0 | 9 |
| Position and rings | 7 | 3 | 0 | 18 |

With rings the strongest region touched one additional defect at each seed, but none cleared calibration. The only correct alarm was connector 019 at seed 7 with position alone. The outline scored 59.37% Dice. Three healthy connectors scored at least as high. The other position fit also localized part of 019 but ranked it below 48 healthy connectors. A lower alarm limit cannot reliably resolve this conflict.

## Are correct regions farther down the list?

We [refitted the ring models](material_ranking.py) and verified the original thresholds, every healthy maximum and each first-choice overlap count. For each defective photo we scan the ranked regions to find the first with any correct overlap. This uses annotations for diagnosis and cannot serve as an inference rule. A second version adjusts surprise by its mean and spread at each site using 48 additional healthy training photos excluded from the fit. We average each site's variance with the mean variance across sites to limit amplification in nearly constant areas. We recalibrate on healthy validation images after this adjustment.

| Ring model | Seed | First choice touches damage | Any candidate touches damage | Healthy alarms |
|---|---:|---:|---:|---:|
| Original | 42 | 3 | 5 | 9 |
| Original | 7 | 3 | 4 | 18 |
| Adjusted by site | 42 | 3 | 3 | 20 |
| Adjusted by site | 7 | 3 | 4 | 31 |

The spatial adjustment raised false alarms at both seeds. No ring model recovered a defect at the calibrated threshold. Bottle 084 ranked second and third before adjustment. None of the seven breakfast boxes or five screw bags contained a candidate with even one correct pixel in either version at either seed. The fixed site cutoff excludes these defects before region ranking. A promising next experiment would compare the observed detail with healthy examples of the same moving part at a similar pose. The current evidence gives little reason to further adjust the final alarm threshold. The existing inspector is unchanged.

## Reproduction

Use the [five ordered roots](LIVE_INVENTORY.md) with the vision environment active. In each report input 0 is the control and input 1 the comparison. The first report gives healthy count, healthy alarms, defect count, defect alarms, correct alarms and matching first choices with Dice, healthy rank count and alarm status. The second gives healthy alarms, defect alarms, correct alarms and first matching region ranks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m material_likelihood_check "$seed" "${roots[@]}" | cmp - "material_likelihood_$seed.txt" || exit 1
    python -B -m material_ranking "$seed" "${roots[@]}" | cmp - "material_ranking_$seed.txt" || exit 1
done
python -B -m material_likelihood_report
python -B -m material_ranking_report
python -B -m unittest tests.test_material_likelihood tests.test_texture_relation tests.test_context_density tests.test_context_region
```
