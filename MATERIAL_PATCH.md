# Finding a foreign object inside a mixed material

The [shortage experiment](MIXTURE_DEPLETION.md) flagged a damaged box and a healthy one when it used color proportions alone. A dark patterned biscuit covers much of one compartment in damaged box 004. Healthy box 044 has a different arrangement of ordinary food. A count of colors loses the distinction between a cluster of unusual patches and scattered variation.

## What changed

We reuse the material regions discovered from healthy training photos. Only breakfast boxes qualified among the five products. For each region we train two neural density models to recognize common combinations of brightness, color differences and texture. The inputs describe neighborhoods 9 and 21 pixels across at half resolution. Each model trains for 600 steps on healthy photos. The two models start from seeds 42 and 7.

We average their scores, smooth over seven grid cells per side and compare the peak with the highest response on healthy validation images in that region. This makes a group of unusual patches more important than a single unusual pixel. The seed 7 model alone fell just below its validation limit on 004. Both models found 038. The shared ensemble found both and left healthy 044 clear.

The new inspector fills only empty predictions. It starts with the connected area around the peak above 30% of its score. It estimates the color and texture of this patch and uses Otsu's method to separate similar pixels from their surroundings. If this expansion would cover at least half the learned region's area, we keep the rough mask. This last rule protects against expansion into ordinary food of similar color.

| Box | Annotated pixels | Rough area | Expanded area | Selected area | Correct pixels | Dice |
|---|---:|---:|---:|---:|---:|---:|
| 004 | 13,863 | 1,728 | 15,515 | 15,515 | 12,519 | 85.23% |
| 038 | 3,337 | 5,184 | 94,846 | 5,184 | 3,190 | 74.87% |

## Controls

| Outline choice | Pooled box structural Dice, seeds 42 / 7 | Mean per damaged box | Boxes with overlap |
|---|---:|---:|---:|
| Earlier predictions | 87.90 / 87.94 | 53.68 / 53.03 | 65/90 |
| Rough only | 88.03 / 88.07 | 54.75 / 54.11 | 67/90 |
| Always expand | 85.71 / 85.75 | 54.70 / 54.06 | 67/90 |
| Limit expansion | 88.36 / 88.40 | 55.46 / 54.81 | 67/90 |

Two separate fits produced the same 87 box proposals, scores above threshold and mask counts. The earlier predictions already covered 85 of those photos with nonempty masks. All other final counts stayed unchanged. Earlier stages used archived measurements from the single early mixture replay. Both columns use the same new ensemble. They measure its effect on two earlier runs.

The texture scales, smoothing and outline choices reflect inspection of benchmark failures. This is a retrospective result on two additional examples. Generalization and the value of the expansion rule on independent data remain open. The next step is to learn when expansion is safe from simulated insertions in healthy photos.

## Reproduce

Run from the repository root in the project environment. The collector reads the five datasets and emits JSON. The replay compares the saved counts with the earlier predictions.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.material_patch "${roots[@]}" | cmp - normal_parts_material_patch_results.json
python -B -m normal_parts.material_patch_results "${roots[@]}"
```
