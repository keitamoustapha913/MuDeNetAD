# Do sustained deviations make better warnings?

The [appearance network](CONTEXT_DENSITY.md) required a single peak stronger than any healthy validation peak. A large region with a moderate score could be missed. We refit the collection-wide networks on all five products at seeds 42 and 7. We verified the earlier thresholds and prediction counts for every photograph before comparing the following rule on the same score maps.

Group neighboring scores above the 99.5th percentile of healthy validation pixels. Sum the amount above that level in each group and require the sum to exceed the largest sum on any healthy validation photo. A second version raises the level at each location to at least its own 95th percentile. All comparisons use the same test photos that informed development.

| Product | Peak structural Dice | Region structural Dice | Peak healthy alarms | Region healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottles | 43.70 / 48.29% | 51.14 / 51.96% | 4 / 2 | 2 / 2 |
| Breakfast boxes | 0.04 / 0.03% | 0.76 / 0.00% | 0 / 0 | 0 / 0 |
| Screw bags | 39.84 / 36.96% | 39.50 / 34.69% | 2 / 3 | 2 / 2 |
| Pushpins | 3.87 / 4.48% | 2.99 / 2.99% | 28 / 25 | 37 / 43 |
| Splicing connectors | 27.27 / 16.67% | 38.66 / 32.77% | 4 / 4 | 6 / 5 |
| All five | 15.93 / 16.13% | 18.78 / 17.65% | 38 / 34 | 47 / 52 |

The region rule touched 109 and 104 of 432 damaged photos, up from 91 and 84. Raising the local level increased pushpin false alarms to 57 and 51. Changing the level also changes the largest normal region used for calibration. A stricter pixel cutoff can still yield more image warnings. As a supplement to the bag inspector the region rule also reduced mean structural Dice from 24.43 / 22.19% to 20.69 / 20.11%. It remains an experimental comparison.

Use the same five roots as the [peak study](CONTEXT_DENSITY.md). The last digit of the audit key indicates whether the local level was enabled.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_region_check "${roots[@]}" | cmp - context_region_results.txt
python -B -m context_region_audit
python -B -m unittest tests.test_context_density tests.test_context_region
```
