# Where could a missing item have been?

The [contents network](SITE_REGION_CONTENTS.md) learned a foreground score whose total in each compartment stays similar across normal photos. It could identify empty compartments but marked the entire surrounding partition. On five empty trays the warning covered all 240,640 pixels. The annotated interiors occupied roughly 184,000 to 187,000 pixels.

The [footprint comparison](normal_parts/site_cell_footprint.py) uses the network's training scores. It requires the largest median foreground amount among compartments to be at most 1.5 times the smallest. We only review warnings covering at least one complete compartment. Only pushpins qualified.

We compare three estimates of the area an item could occupy. The first uses pixels where the summed training score exceeds half a pixel of evidence. The second draws a convex hull around these locations separately within each compartment, filling gaps between observed positions. The third allows a one-pixel margin on the 128 by 128 grid. We intersect each outline with the original content warning. The hull and margin are manually chosen operations. Stricter evidence thresholds of two and five produced lower combined scores in exploratory comparisons.

| Pushpins, seeds 42 / 7 | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 81.694 / 82.097 | 3.416 / 3.424 | 76.224 / 75.690 |
| Observed | 85.703 / 86.486 | 3.520 / 3.514 | 79.358 / 79.013 |
| Convex hull | 87.480 / 88.075 | 3.512 / 3.508 | 81.142 / 80.613 |
| Expanded hull | **88.542 / 88.976** | 3.510 / 3.506 | **82.249 / 81.583** |

The fresh pushpin evaluation reproduced all four policies. The review applied to 49 photos in each run. Mean combined Dice per defective photo rose from 38.406 / 38.752% to 40.592 / 40.936%. Overlap remained at 81 of 91 logical cases and 16 / 17 of 81 damaged products. The detector still flagged 30 / 32 of 138 healthy trays.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --footprint ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
