# How far does the color change extend?

The [registered variant detector](SITE_REGISTERED_IDENTITY.md) could mark most of the liquid when only part of it differed. Other bottles that lacked the expected color received a small warning elsewhere. We wanted to distinguish a partial change from a complete one.

The [profile experiment](normal_parts/site_chroma_profile.py) reuses the positions and axis of two discovered components, the learned variant mask and the alignment to the healthy reference. For each occupied row of that mask, we measure the average difference between the strongest and weakest color channels. A gray pixel has a difference of zero. Only bottles qualified for the registered identity check.

## Teaching extent with synthetic changes

In each training batch we weaken color over a random length from either end of a healthy profile. We include unchanged profiles and complete changes. Sometimes we leave a band untouched inside the affected area to simulate an intervening label. A small network learns which rows were selected, including the hidden ones. We compare three versions.

- The raw model sees the profile divided by the training median. It mistakes some naturally different colors for defects.
- The calibrated model sees only the shortfall below 75% of each row's training minimum, with a floor of one on the denominator. Both models must exceed the highest mean score on healthy training and validation examples.
- The supported version uses the calibrated network for the outline and instead requires three or more rows below half their healthy minimum for an alarm.

The direct controls use the same three-row condition and mark either the whole variant mask or the affected halves of its occupied rows.

## Bottle results

Pooled Dice percentages are shown as seed 42 / seed 7.

| Method | Logical | Structural | Combined |
|---|---:|---:|---:|
| Previous | 78.780 / 78.326 | 55.887 / 57.847 | 75.069 / 74.949 |
| Whole area | 79.253 / 79.283 | 55.887 / 57.847 | 75.580 / 75.840 |
| Affected halves | 82.154 / 82.165 | 55.887 / 57.847 | 77.872 / 78.120 |
| Raw network | 67.744 / 66.770 | 51.290 / 55.337 | 64.957 / 64.826 |
| Calibrated network | 82.182 / 82.179 | 55.887 / 57.847 | 77.829 / 78.058 |
| Supported network | **82.369 / 82.295** | 55.887 / 57.847 | **78.003 / 78.178** |

The supported network revised 25 masks at each seed. Logical overlap stayed at 121 / 125 of 142 bottles. Mean logical Dice per defective bottle improved from 66.636 / 67.623% to 69.364 / 70.772%. The simple half-mask control explains most of the improvement. The simulated pattern, evidence cutoff and alternatives were informed by benchmark errors. Generalization remains untested.

## Reproduction

The final column uses the supported network after the [color inventory review](SITE_COLOR_INVENTORY.md).

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --extent ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
