# Finding added objects with reflective surfaces

The [faint part experiment](SITE_FAINT_PARTS.md) found only part of an extra assembly in screw bag 068. A component cut from a healthy bag has a useful surface texture, but its outline may be very different from an unexpected object. We tested whether training on that texture inside a wider variety of shapes could improve localization.

## Training and inspection

The [insertion model](normal_parts/site_insert_shapes.py) reuses the 163 aligned healthy parts and the region where bright material frequently appears. For each seed we drew 2,400 crops from healthy training photos. Half stayed intact. For the other half we mapped a part onto a rotated shape ranging from an ellipse to a rounded rectangle. We changed its brightness and tint and sometimes added dark spots with bright rims to imitate reflections. The entire shape supplies the training mask.

A convolutional network trained for 1,000 steps on brightness, local contrast and color differences. We averaged its predictions over four reflected views. The detector measures the area, brightness and texture of candidate regions against the healthy parts. It checks for thin shapes, broad shapes with isolated reflections, or unusually textured shapes in frequently reflective regions. Thin shapes can fill an empty prediction. Broad inventory warnings are protected. None of the 60 healthy validation images produced an eligible candidate at either seed, so the validation cutoff stayed at zero.

## What changed

We trained fresh networks and evaluated all 341 bag photos. Predicted area, annotated area and overlap matched a replay from the prototype score maps for every photo and seed. Only four damaged photos changed. Pairs below show seeds 42 and 7.

| Damaged photo | Previous Dice (%) | New Dice (%) |
|---|---:|---:|
| 060 | 77.647 / 27.889 | 75.986 / 86.176 |
| 062 | 75.284 / 80.057 | 85.888 / 88.538 |
| 068 | 34.768 / 68.451 | 81.759 / 75.647 |
| 081 | 0 / 0 | 80.881 / 78.898 |

The outline on 060 regressed by 1.661 percentage points at seed 42. For the same selected candidates, keeping the initial connected regions gave 83.278% and 81.127% pooled structural Dice. Tightening weak boundaries and extending broad shapes by two pixels raised those scores to 83.568% and 81.482%.

| Screw bag measure | Previous | With insertion review |
|---|---:|---:|
| Logical Dice (%) | 92.103 / 91.240 | 92.103 / 91.240 |
| Structural Dice (%) | 81.890 / 79.579 | 83.568 / 81.482 |
| Mean structural Dice per damaged photo (%) | 70.237 / 69.354 | 71.905 / 71.218 |
| Combined Dice (%) | 91.905 / 91.034 | 91.934 / 91.074 |
| Damaged photos with overlap out of 82 | 75 / 75 | 76 / 76 |
| Healthy alarms out of 122 | 1 / 5 | 1 / 5 |

## Five products

Only screw bags used the template route. We reused the other four collections' previous predictions and checked that all bag reference pixel counts were unchanged.

| All 1,568 photos | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.769% | 88.689% |
| Pooled structural Dice | 86.706% | 85.830% |
| Pooled combined Dice | 88.565% | 88.413% |
| Mean combined Dice per defective photo | 68.224% | 68.019% |
| Structural misses out of 432 | 115 | 116 |

Both runs pass 14 of 15 pooled product targets. Screw bag structural Dice remains below 85%. The synthetic shapes, acceptance rules and outline adjustments are hand-designed and informed by benchmark failures. This experiment provides retrospective evidence on familiar images. It does not establish that the same network can discover the appropriate shapes for an unseen product.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --insert-shapes "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--faint-parts` for the preceding configuration.
