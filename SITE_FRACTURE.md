# Which end broke off?

A short fragment can fit either end of a healthy component. The [previous detector](SITE_SURFACE.md) placed most of the missing material on the wrong side in pushpin photo 015. Its prediction covered only 39 of 473 marked pixels.

We reused the normal silhouette learned from recurring landmarks. We virtually cut it at different depths from either end and try to align the surviving piece. Bright detail along the expected thin extension helps distinguish the two orientations. The candidate must cover more than one fifth of the typical body area to replace the earlier warning. Smaller losses are especially vulnerable to alignment error.

| Pushpin experiment | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 79.20% | 77.33% |
| Shape match without directional evidence | 80.58% | 79.74% |
| Directional match without minimum area | 81.36% | 80.62% |
| Directional match with minimum area | 82.47% | 80.93% |

Mean Dice per damaged photo rose to 75.08% and 73.22%. Complete misses fell from three and five to one and two. Both runs still raised one false alarm in 138 good trays and achieved 91.99% logical Dice. The other four products were unchanged. The decision threshold and direction weighting were investigated on this benchmark and remain engineered.

Run `python -m normal_parts.site_fracture_results` for the comparisons. To regenerate the cut candidates, use `python -m normal_parts.component_completion_check 42 ROOT OUT_DIR --stage cut` and repeat with 7. Both fresh fits matched all 310 archived per-photo overlap and area records each. Only evaluation uses annotations.
