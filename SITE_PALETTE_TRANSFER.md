# Finding previously missed damage using local color examples

The [pair classifier](SITE_PAIR_TRANSFER.md) improved outlines but left 236 and 227 damaged photos with no overlap. We inspected empty predictions across products. Several contained patches of unfamiliar color. The new check runs only on empty masks. It cannot remove a false alarm or repair a misplaced nonempty prediction.

## Detecting unfamiliar colors

Divide a healthy photograph into 64-pixel squares. In each square, record all observed colors after reducing each channel to 32 levels. At each test pixel measure the distance to the nearest observed color for its square. The global control stores one palette for the whole image.

Average distances over 15 and 35 pixel windows. The smaller window must exceed twice its healthy validation maximum and 0.8. The larger must exceed 1.5 times its validation maximum and 0.3. Either window can trigger review. The floors prevent a few rare pixels from dominating when validation distances are nearly zero. We chose the windows and thresholds after examining the benchmark, including healthy reflections.

## Learning the outline

For each product, sample 320 healthy training crops of 96 by 96 pixels. Add an elliptical color change with random strength, dimensions and edge blur. Keep edits that trigger the check. Sample 256 pixels per retained crop and teach a small network to predict whether each falls inside the ellipse. The input describes distances at five scales, both log transformed and relative to each scale's peak. It includes no product name or component coordinates.

All outlines follow the connected region containing the strongest nine-pixel average. The direct control uses 20% of that peak. The neural variants use predicted probabilities above 0.5 unless specified. We compare training on the target alone, transferring from all four other products, pooling all five into one model and shifting the training labels by one example. The held-out test excludes the target only from neural outline training. The palette and alarm calibration always use target normals.

## What helped?

Pairs show training seeds 42 and 7. Mean Dice gives each damaged photo equal weight, including complete misses.

| Method | Pooled structural Dice | Mean structural Dice | Misses out of 432 |
|---|---:|---:|---:|
| Previous | 67.236 / 61.326% | 29.307 / 29.873% | 236 / 227 |
| Global palette, direct | 67.326 / 61.399% | 32.012 / 32.390% | 221 / 213 |
| Local palettes, direct | 68.043 / 62.108% | 35.495 / 35.654% | 198 / 191 |
| Shifted labels | 67.236 / 61.326% | 29.307 / 29.873% | 236 / 227 |
| Target training only | 67.996 / 62.041% | 35.758 / 35.536% | 198 / 191 |
| Other four products | 67.991 / 62.060% | 35.660 / 35.804% | 198 / 191 |
| Other four at 0.25 | 68.077 / 62.128% | 35.570 / 35.761% | 198 / 191 |
| Other four at 0.10 | 68.095 / 62.166% | 35.211 / 35.471% | 198 / 191 |
| One shared model | 67.994 / 62.052% | 35.709 / 35.729% | 198 / 191 |

Spatial conditioning accounts for most of the improvement. The shared network performed slightly better on mean Dice than direct outlines and slightly worse on pooled Dice. Neither neural training nor a looser threshold recovered any additional photos over the direct local check. We report the shared model to test one set of neural weights across products. Earlier stages still use multiple discovery and decision rules.

## Shared outline model across all five products

| Product | Logical Dice | Structural Dice | Combined Dice | Newly overlapped damaged photos |
|---|---:|---:|---:|---:|
| Juice bottle | 86.872 / 87.011% | 85.876 / 86.092% | 86.758 / 86.917% | 1 / 0 |
| Breakfast box | 86.106 / 82.405% | 72.628 / 63.229% | 82.687 / 78.500% | 3 / 3 |
| Screw bag | 80.299 / 85.074% | 50.233 / 50.617% | 79.781 / 84.527% | 11 / 11 |
| Splicing connectors | 95.386 / 95.327% | 22.098 / 22.458% | 91.035 / 91.084% | 2 / 2 |
| Pushpins | 91.820 / 91.820% | 46.520 / 33.473% | 91.206 / 90.506% | 21 / 20 |
| **All five** | **87.019 / 87.633%** | **67.994 / 62.052%** | **85.013 / 85.198%** | **38 / 36** |

One additional logical bottle defect had overlap in each run, leaving 25 logical misses out of 561. Healthy alarms remained 14 / 19 out of 575. Connectors account for 65 / 68 structural misses and have the lowest mean structural Dice at 7.099 / 6.780%. Only bottles meet the pooled structural target. This is a retrospective experimental replay. The stronger hybrid results are separate.

We reused upstream pair-transfer count records. We reloaded images, refit palettes and reproduced the direct and transferred outline counts for each product. The pooled network was fitted twice on the same simulated examples and reproduced the shared per-photo records. We verified classes, mask areas and overlap bounds against all 1,568 photos per seed. The two seeds share the same test split.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --palette
python -m unittest discover -s tests -p test_site_palette_transfer.py
```
