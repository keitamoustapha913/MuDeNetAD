# Can the rest of a product predict what belongs in one hidden region?

A physical damage detector that learns from [simulated marks](CURVED_FACTOR.md) can depend heavily on the specific edits. This standalone experiment uses intact normal photographs for both input and supervision. We use the same procedure with a fresh fit for each product. The existing five-product inspector stays unchanged.

## Learning without supplied parts

The [model](masked_inventory.py) resizes a photograph to 128 by 128 and measures the average and spread of each color channel in 4 by 4 patches. It learns 32 appearance types by clustering 32,768 training samples. A type is a familiar local appearance. It need not correspond to a complete physical object.

Each of 16 square regions contains 64 patches. We count the fraction assigned to each type. A baseline learns the typical distribution for each region, with one extra count per type for smoothing. A neural network receives the standardized counts with one whole region set to zero. It predicts corrections to the log probabilities for the hidden region from the remaining 15. We minimize cross entropy against its actual fractions. We repeat the masking for each region during inference.

The [validation experiment](masked_inventory_check.py) compares three predictions of a normal region. The first uses location alone, the second uses the rest of the same photograph and the third uses the context prediction from the preceding validation photograph in sorted order with wraparound. We report cross entropy in natural log units per patch. Smaller is better. The last column counts how often the correct context beats the shifted one, giving half credit to ties.

| Product | Location | Correct context | Shifted context | Correct wins |
|---|---:|---:|---:|---:|
| Juice bottles | 2.256 / 2.308 | 1.965 / 2.017 | 2.874 / 2.939 | 94.0% / 92.6% |
| Breakfast boxes | 2.820 / 2.849 | 2.880 / 2.902 | 2.988 / 3.036 | 66.1% / 64.4% |
| Screw bags | 2.789 / 2.809 | 2.764 / 2.791 | 3.009 / 3.031 | 75.0% / 73.4% |
| Pushpins | 3.044 / 2.995 | 2.968 / 2.927 | 3.185 / 3.155 | 86.8% / 87.3% |
| Splicing connectors | 3.163 / 3.160 | 3.237 / 3.220 | 3.365 / 3.335 | 67.6% / 69.5% |

Pairs show seeds 42 and 7. Correct context beat shifted context in all ten comparisons. The location baseline predicted breakfast boxes and connectors better than the network at both seeds. The shift control can also detect shared illumination or camera movement. It does not establish semantic reasoning.

## Does this help real localization?

For each patch we score the negative log probability of its observed type. We also try subtracting the location-only score. We smooth over 3 by 3 patches, then resize to the inspection grid. Each method uses its own maximum smoothed score across the healthy validation grids as its threshold.

| Method | Logical Dice | Structural Dice | Combined Dice | Mean combined Dice | Defective photos touched | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Location | 8.15 / 5.65 | 3.43 / 2.13 | 7.68 / 5.31 | 3.66 / 2.42 | 133 / 88 | 40 / 13 |
| Neural context | 14.99 / 17.82 | 5.66 / 4.03 | 14.14 / 16.56 | 5.39 / 4.71 | 148 / 115 | 3 / 14 |
| Context minus location | 15.40 / 18.23 | 5.29 / 4.36 | 14.51 / 16.99 | 4.25 / 4.41 | 117 / 111 | 11 / 21 |

Dice values are percentages. Neural context improved all three pooled scores in both runs. Nevertheless, even before thresholding, its strongest point landed on a defect in only 263 / 238 of 993 defective photos. Predicting a hidden region's composition does not by itself identify individual objects or their outlines. The fixed grid can divide objects and merge unrelated parts. The model falls far below the project targets.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md). The [audit](masked_inventory_audit.py) checks annotated areas and counts against the 1,568 baseline photos and counts healthy pixels once per combined evaluation. Each [saved group](masked_inventory_results.txt) gives defective count, annotated, correct and predicted pixels, photos touched, healthy count, healthy alarms, mean Dice and peaks inside defects.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
    python -B -m masked_inventory_check "$seed" "${roots[@]}"
done | cmp - masked_inventory_results.txt
python -B -m masked_inventory_audit masked_inventory_results.txt
python -B -m unittest tests.test_masked_inventory
```
