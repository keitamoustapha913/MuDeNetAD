# Which parts belong to an overfilled position?

The [missing-part experiment](SLOT_DENSITY.md) worked best when the only problem was a vacant position. Pushpin images with both missing and extra peaks were harder. An inspection of development failures showed that some predicted vacancies missed the annotation entirely while the extra peaks overlapped it.

## Why a real part could appear missing

The landmark networks learned an expected count from normal photographs. The spatial detector kept the strongest peaks up to that count plus one. If several extra parts scored highly, a normal occupant could fall below the cutoff. The one-to-one assignment then had no candidate for its position.

We kept the earlier alarm decisions. Only images already flagged for an extra peak enter this experiment. When the original candidate list fills with confident peaks we request up to twice the expected count plus one, applying the same confidence threshold. We then repeat the one-to-one assignment. This is still a finite search. Lower-ranked candidates can be spurious.

## Two different localization questions

For an **empty position** we reuse the earlier footprint learned from variation across normal photographs. For an **overfilled position** we want to know which objects are sharing it. The one-to-one assignment labels one object as the occupant and a second as surplus. If the two are interchangeable, that choice can be arbitrary.

We fit a [neural classifier](normal_parts/peak_overflow.py) to predict each peak's position identity independently. Complete normal photographs provide the training targets through one-to-one assignment to the usual centers. During inference several peaks can receive the same identity. For every extra peak, we mark all peaks assigned its identity. The comparison assigns each peak to its nearest usual center instead.

To trace the **visible surfaces**, a [second network](normal_parts/peak_surface.py) learns colors from the normal photographs. Positive samples lie within 0.35 landmark radii of a peak. Negative samples lie between 1 and 1.5 radii away. These are approximate labels. At inference we keep the connected region of positive pixels closest to the peak inside its original disk. We retain the disk if no positive pixel lies within half a radius. A control draws a circle with approximately as many pixels as each traced region, including ties at its edge.

## Pushpin diagnostic

Pairs give seeds 42 / 7. The following percentages are mean logical Dice on the 40 / 37 defective pushpin photographs with an extra peak in the original assignment. Other logical images are included in the full results below.

| Projection | Mean Dice |
|---|---:|
| Original missing footprints and extra disks | 34.47 / 28.18 |
| Only missing footprints | 19.61 / 14.65 |
| Only extra disks | 21.99 / 21.16 |
| Longer candidate list only | 40.69 / 34.22 |
| Learned position identities with original list | 42.64 / 36.29 |
| Longer list and nearest center | 50.12 / 43.30 |
| Longer list and learned position identities | 51.62 / 45.31 |
| Learned identities and resized circles | 45.91 / 36.82 |
| Learned identities and traced surfaces | **60.57 / 51.80** |

The longer list found more confident peaks in 17 / 15 of these photographs. It reduced the number of unfilled positions in 14 / 12. This measures a change in the assignment. The annotations do not directly identify which peak belongs to which position. Grouping by nearest center accounted for most of the benefit of grouping. The neural classifier added 1.50 / 2.01 percentage points over this control. The comparison with resized circles suggests that the location of the traced pixels matters as well as their area.

## Does tracing help on other products?

Tracing all extra peaks reduced breakfast-box mean logical Dice from 15.07% / 11.25% with grouped disks to 10.81% / 10.69%. Connector scores fell from 14.08% / 14.89% to 13.50% / 14.30%. A small connected color region can cover too little of an anomalous compartment or assembly.

After seeing these regressions, we tried a single rule based on normal measurements. We compare the median area of the learned missing-position footprints to the area of one original disk. We trace visible parts only when this median is at least twice the disk area. This is a rough test for room to hold two parts. It does not prove that two shapes fit. All other cases keep the grouped disks. The criterion is manually designed and retrospective. We refit the landmark detectors to measure disk areas without using test images.

The rule selected tracing only on pushpins at both seeds. The screw-bag detector had no fixed positions. The other three products used grouped disks. In a separate refit, all seven projections that predated surface tracing reproduced their per-image counts exactly.

## Full logical evaluation

Mean Dice includes each of the 561 logical test images, with zero for misses. Pooled Dice combines pixel counts across those images and the 575 clean images. All Dice scores are percentages. These figures describe the experimental branch. The full hybrid detector remains unchanged.

| Method | Pushpin mean Dice | Pushpin pooled Dice | Five-product mean Dice | Five-product pooled Dice |
|---|---:|---:|---:|---:|
| Previous projection | 50.07 / 48.66 | 75.30 / 75.00 | 27.36 / 26.47 | 30.24 / 29.42 |
| Longer list and learned grouping | 57.61 / 55.62 | 78.64 / 77.83 | 28.61 / 27.67 | 30.87 / 29.98 |
| Always trace | 61.55 / 58.26 | 80.62 / 79.48 | 28.52 / 27.93 | 29.24 / 28.99 |
| Choose by normal area | **61.55 / 58.26** | **80.62 / 79.48** | **29.25 / 28.10** | **30.92 / 30.00** |

Among the affected pushpin photographs, 38 of 40 and 35 of 37 improved over the previous projection. The others tied. Across all 91 logical pushpin images, misses fell from 17 / 18 to 16 / 17. Pooled Dice exceeded 80% only at seed 42. Breakfast-box mean Dice rose from 14.89% / 10.78% to 15.07% / 11.25%, although five individual images at seed 42 got worse. The other three product scores were unchanged.

The main improvement was more accurate masks on already detected defects. Across all five products, 293 logical defects still had no overlap at each seed, down from 294. Clean alarms remained at 21 / 38. The procedure only revisits images with surplus alarms and therefore cannot recover defects on images where the detector never raised an alarm.

## Reproduction

The [test archive](normal_parts_peak_overflow_results.json) stores truth sizes, numbers of additional candidates, remaining vacancies, extra peaks, marked occupants and paired intersection and prediction pixel counts. The [disk measurements](normal_parts_peak_capacity_results.json) come from independent normal fits. The [replay](normal_parts/peak_overflow_results.py) verifies the extra alarm keys and earlier pixel counts and checks conservation of the number of assigned peaks. Images without extra peaks retain their earlier masks.

From the repository root in the vision environment with the datasets unpacked, run the following.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.peak_capacity "$seed" "${roots[@]}" > "$out/$seed-disk.json"
    python -m normal_parts.peak_overflow_check "$seed" "${roots[@]}" --surface > "$out/$seed.json"
done
python - "$out" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
expected = json.loads(Path('normal_parts_peak_capacity_results.json').read_text())
for seed in ('42','7'):
    assert json.loads((out / f'{seed}-disk.json').read_text()) == expected[seed]
PY
python -m normal_parts.peak_overflow_results "$out" | cmp - normal_parts_peak_overflow_results.json
python -m normal_parts.peak_overflow_results
python -m unittest tests.test_peak_overflow tests.test_area_landmarks tests.test_slot_density tests.test_exposure tests.test_ray_inventory tests.test_landmark_contrast
```
