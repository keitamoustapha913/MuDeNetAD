# Which materials crossed the boundary?

The [local material review](SHARED_PATCHWORK.md) missed nearly half the annotated pixels on breakfast box 079. Two materials were mixed together. The original prediction largely covered one side. On seven other photos it covered both sides but included some of the tray.

## Learn what belongs on each side

The [optional model](normal_parts/shared_scatter.py) finds compartments with two learned subregions. It uses their positions as provisional labels to teach a small network to recognize each material from local color and texture. All training and calibration photos are healthy.

Ambiguous predictions can result from either a mixture or a damaged surface. We therefore measured how often each material appeared inside the other's usual territory. In photo 079 the first model found evidence of crossing in both directions, about 4% in one direction and 91% in the other. When one material completely replaced another on logical photo 078, the readings were 0% and 100%.

We allow expansion when the geometric mean of the two fractions exceeds 15%. We also trim full-area predictions. In either case the earlier warning must cover more than a third of the compartment by area without exceeding its size, each material must have more than 10% average support, and at least three quarters of the compartment must appear occupied. To estimate occupancy we learn a saturation threshold from normal photos and check how much of a 17-pixel neighborhood exceeds it. The selected outline uses a majority vote.

These rules reflect retrospective experimentation. Comparing areas alone does not establish that the existing prediction is inside the same compartment. The system still depends on engineered selection rules.

## Results

The following pairs give seeds 42 and 7. The two runs use the same test images.

| Breakfast box comparison | Structural Dice | Combined Dice |
|---|---:|---:|
| Previous material review | 78.34 / 77.18% | 81.16 / 80.86% |
| Expand on high uncertainty | 75.00 / 75.65% | 79.39 / 80.42% |
| Trim full-area predictions only | 79.85 / 78.62% | 81.54 / 81.24% |
| Two-way evidence with full compartment | 79.97 / 78.90% | 81.55 / 81.29% |
| Two-way evidence with 25% occupancy cutoff | 80.99 / 79.88% | 81.80 / 81.54% |
| Two-way evidence with 75% occupancy cutoff | 80.51 / 79.38% | 81.70 / 81.43% |
| **Two-way evidence with majority vote** | **81.73 / 80.59%** | **81.99 / 81.73%** |

The selected policy changed the same eight damaged photos in both runs. On 079 overlap rose from 58,100 / 55,160 to 105,521 of 105,989 annotated pixels. All healthy and logical counts stayed unchanged. Structural excess pixels fell to 197,750 / 268,031. The remaining 38 complete misses in 90 damaged photos are unchanged. Mean structural Dice per damaged photo is only 38.97 / 38.50%. The 85% pooled target remains open.

Across all five collections the inspector now reaches 80.97 / 80.26% pooled structural Dice. This number gives large defects more weight. The four unchanged collections use previous measurements. Twelve of fifteen product targets pass.

## Verification

The preceding material review was refit on healthy photos and checked on all 275 test photos at both seeds. The new stage was independently refit and reproduced every proposal score, area and intersection on those same photos. The report combines those measurements using the live selection function. These checks verify the stages separately. They do not compare final masks pixel by pixel.

Run from the repository root in the vision environment. To regenerate the archives, omit the verify flag and pipe the JSON output through gzip and base64 as shown in the previous review.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_scatter_check .artifacts/cross/breakfast_box "$seed" --verify
done
python -B -m normal_parts.shared_scatter_report
python -B -m unittest tests.test_shared_scatter
```
