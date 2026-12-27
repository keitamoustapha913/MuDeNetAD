# Learning the outline of a missing section

The [shared patch classifier](MOULD.md) selected suspicious locations, then a brightness rule drew each outline. We kept the locations fixed and replaced that rule with a network trained to assign a damage probability to each pixel. This experiment isolates the quality of the outline. It cannot recover defects that never reach this stage.

## Training and prediction

We pooled 32-pixel crops from normal examples of all five products. Each input contains the observed brightness, its normal mean and standard deviation, and the standardized difference. We drew irregular marks with varying length, width, angle and opacity in two thirds of each batch. The network learned their outlines from the simulated masks. Training used 650 batches per network and no real defect annotations.

We compared two ways to weight a damaged pixel during training. Giving it three times the weight of an intact pixel helped the network cover damage, but it sometimes included neighbouring material. Equal weights could leave out parts of the damage. The selected model averages probabilities across both weightings and two starts per weighting. Run A uses 42 and 7. Run B uses 13 and 31. Both use a Dice term alongside binary cross entropy.

We keep the connected region above 50% probability that contains the strongest response within three pixels of the selected point. The previous location selector, this neighbourhood and the probability threshold remain design choices. Predictions from stages before the patch classifier remain protected.

## Real defects

Only two previously empty predictions qualified for a new outline. Both were breakfast boxes. These scores pool just their pixels.

| Outline method | Run A Dice | Run B Dice |
|---|---:|---:|
| Previous brightness rule | 86.55% | 86.55% |
| Weighted cross entropy | 88.60% | 85.49% |
| Weighted cross entropy with Dice | 87.03% | 85.13% |
| Equal weights with Dice | 85.74% | 88.32% |
| Average of both weightings with Dice | **89.14%** | **89.28%** |

| Photo | Previous Dice | New Dice A / B | Marked pixels | Predicted pixels A / B | Overlap A / B |
|---|---:|---:|---:|---:|---:|
| 001 | 83.48% | 87.75% / 90.64% | 394 | 308 / 343 | 308 / 334 |
| 002 | 87.38% | 89.54% / 88.90% | 1,217 | 1,258 / 1,413 | 1,108 / 1,169 |

Fresh training from the original photos reproduced all validation curves and per-photo counts for the mixed model at both starts. All other predictions were unchanged in the five-product replay. The mean structural Dice over 90 damaged boxes rose from 45.39% to 45.46% and from 42.60% to 42.70%. There were no additional detections.

## What synthetic validation can tell us

We drew four fresh simulated marks per normal validation photo and measured mean crop Dice at 50%. The table compares the same two starts with and without the Dice term at triple weight.

| Collection | Weighted cross entropy A / B | With Dice A / B |
|---|---:|---:|
| Breakfast boxes | 43.79% / 42.98% | 48.08% / 47.36% |
| Pushpins | 16.68% / 24.94% | 37.56% / 26.02% |
| Screw bags | 30.14% / 32.93% | 41.21% / 38.56% |
| Splicing connectors | 13.95% / 17.27% | 42.29% / 30.81% |
| Juice bottles | 50.60% / 52.21% | 54.87% / 53.57% |

The Dice term improved all ten synthetic comparisons. It did not consistently improve the real outlines. Choosing the probability threshold that maximized synthetic validation Dice reduced the mixed model's two-photo pooled Dice to 86.52% and 84.28%. We selected the fixed threshold and the mixture after reviewing benchmark results. Two real examples do not establish generalization. The other four products contributed training and validation crops but no real examples eligible for a changed prediction.

## Reproduce

The first loop retrains the models from good photos and reuses the saved patch scores. The final two commands replay committed counts without training.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7; do
    for kind in weighted overlap equal mixed; do
        python -m normal_parts.fissure_check /tmp/fissure "$seed" "$kind" "${roots[@]}"
    done
done
python -m normal_parts.fissure_results /tmp/fissure
python -m normal_parts.fissure_results
python -m normal_parts.five_product_audit
```
