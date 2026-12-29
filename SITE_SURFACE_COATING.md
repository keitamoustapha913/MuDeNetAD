# Learning how a coating changes the surface beneath it

In the [inventory experiment](SITE_PROFILE_INVENTORY.md), the detector missed bright deposits on threaded metal or highlighted most of the screw. On photo 020 the first run highlighted 3,111 pixels without touching the 642 annotated pixels. On photo 031 the second run found most of the deposit but marked 4,713 pixels for a 929-pixel defect.

Normal reflections can also be bright and tinted. A first experiment added random color and intensity shifts to healthy patches. The highest healthy validation response was 3.94, above the strongest correct responses on 020, 022 and 031. Adding a tint left the original texture visible.

## Learning from normal photos

The [coating network](normal_parts/site_surface_coating.py) practices on 17 by 17 crops from downsampled healthy photos. Half stay intact. For the other half, we mix a synthetic material into a circle with random position, size, brightness, color and opacity. As the new material becomes more opaque, less of the original texture shows through. The known circle supplies the training mask. A convolutional network learns to locate the change using the surrounding patch.

The optional review runs after the color check on the template route. It selects compact, bright, warm regions with moderate texture. Color and texture limits use the 90th and 15th–60th percentiles respectively on bright normal patches. The decision threshold is twice the highest qualifying healthy validation response with a floor of 16. The region must fit in the training crop. Earlier warnings covering over 3% of the photo are preserved.

An early version skipped oversized regions before ranking. On photo 057 it replaced a good stain outline with a small fragment at seed 42. We now rank the qualifying regions first and decline the whole replacement when the strongest region exceeds the crop. Neither run changes 057.

## Screw bag results

Each pair shows seeds 42 and 7. A hit means at least one pixel overlaps the annotation.

| Measure | Previous | With coating review |
|---|---:|---:|
| Pooled logical Dice | 92.103 / 91.240% | 92.103 / 91.240% |
| Pooled structural Dice | 76.523 / 73.613% | 79.122 / 76.134% |
| Mean structural Dice per damaged photo | 61.978 / 61.205% | 66.610 / 65.798% |
| Pooled combined Dice | 91.811 / 90.918% | 91.859 / 90.970% |
| Damaged photos with overlap out of 82 | 68 / 69 | 72 / 73 |
| Healthy alarms out of 122 | 1 / 5 | 1 / 5 |

Only five of 341 photos changed in either run. All five improved in both runs.

| Structural photo | Previous Dice | New Dice |
|---|---:|---:|
| 020 | 0 / 0% | 86.677 / 88.558% |
| 022 | 0 / 0% | 85.327 / 76.294% |
| 026 | 52.854 / 0% | 85.867 / 87.440% |
| 031 | 0 / 29.989% | 85.258 / 65.017% |
| 035 | 0 / 0% | 89.583 / 89.249% |

On 031 at seed 7 the new outline covers 473 true pixels instead of 846. It reduces predicted area from 4,713 to 526 pixels. Higher Dice here comes at a cost in coverage.

For a simple comparison we replaced the network score with the local mean green channel minus 160, divided by 20. We kept the region tests and recalibrated on healthy validation images. Structural Dice fell to 73.040% and 70.426%. This comparison supports using learned context over that particular brightness rule.

## Five-product verification

We ran the preceding profile inventory configuration from scratch on 1,568 photos. All 341 screw bag rows at both seeds matched the separate inventory replay in predicted area, reference area and overlap. The other four products took routes that bypass this new check. We refit the coating networks and reran the new stage on the screw bag photos. All pixel counts agreed with a separate in-memory evaluation. We combined those rows with the four unchanged collections.

| All five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.769% | 88.689% |
| Pooled structural Dice | 86.454% | 85.506% |
| Pooled combined Dice | 88.541% | 88.381% |
| Mean combined Dice per defective photo | 67.787% | 67.571% |
| Logical misses out of 561 | 40 | 41 |
| Structural misses out of 432 | 119 | 119 |

Fourteen of 15 pooled targets pass at both seeds. Screw bag damage remains below 85%. Both runs missed 50 of 90 damaged breakfast boxes. Across all categories mean structural Dice was 58.000% and 57.532%. The simulation, route, feature choices and acceptance rules are engineered. Examining benchmark failures influenced their design. Independent generalization remains untested.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --surface-coating "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--profile-inventory` for the preceding configuration.
