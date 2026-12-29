# Learning to recognize bends and breaks

The previous [moving object review](SITE_CELL_SURFACES.md) missed all 16 bent pushpin tips. The plastic bodies had the expected shape and color. The thin metal ends occupied too few pixels to change the amount of foreground in the compartment appreciably.

## How the check works

1. Use the learned foreground colors and typical component area to find candidate bodies. Estimate the longest axis of each body and sample both ends in a common orientation.
2. Select healthy patches with a consistent narrow ridge against dark surroundings. Estimate the usual reach of the ridge from its median color profile. Decline the review if the normal examples provide insufficient support.
3. Make 2,400 synthetic examples by bending the end of a patch or replacing its outer portion with a background color. Train a small convolutional network on equal numbers of original and edited patches in each batch. Use the highest score on healthy validation examples as a lower bound for raising an alarm.
4. Check the image evidence for each high score. Compare straight and bent paths through the visible line. A visible stub followed by a dark gap can also indicate a break. For a bend, mark both the observed and expected paths. For a break, mark the missing length.

The first classifier trained on bends alone also responded to compartment dividers. The combined check rejects candidates without supporting line or gap evidence. The color contrasts, path search, patch proportions and mask widths are hand-designed. The network learns to classify candidate patches. It does not learn the final pixel outlines. We inspected benchmark errors during development, so this is a retrospective experiment.

## Pushpin results

Pairs show seeds 42 and 7. Both runs use the same test photos.

| Metric | Previous | With extension check |
|---|---:|---:|
| Pooled logical Dice | 91.545 / 91.168% | 91.545 / 91.168% |
| Pooled structural Dice | 73.823 / 72.349% | 78.764 / 77.052% |
| Pooled combined Dice | 91.286 / 90.897% | 91.343 / 90.949% |
| Mean structural Dice per damaged photo | 46.990 / 44.548% | 69.254 / 63.979% |
| Bent tips with overlap | 0 / 0 of 16 | 15 / 14 of 16 |
| Damaged photos with overlap | 46 / 43 of 81 | 71 / 65 of 81 |
| Healthy alarms | 0 / 0 of 138 | 0 / 0 of 138 |

The first run changed 26 predictions and recovered 25 complete misses. One new warning missed the annotated defect entirely. The second run changed 22 predictions and recovered 22 misses. No previous overlap was lost. Of 32,867 defective pixels, the runs correctly marked 24,663 and 23,502 out of 29,758 and 28,136 predicted pixels. Both runs remain below the 85% structural target.

## Five-product standalone results

| Pooled metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 87.750% | 87.529% |
| Structural Dice | 68.319% | 68.769% |
| Combined Dice | 85.648% | 85.514% |

Eleven of 15 product-level targets pass. Mean combined Dice per defective photo was 54.141% and 53.810%. The runs missed 220 and 224 of 432 damaged products. Logical misses remained at 61 and 63 of 561, with 10 and 14 healthy alarms among 575 good products.

## Verification and reproduction

We reloaded the pushpin dataset and reran its branch using the existing discovered group. A second run reproduced the predicted, annotated and overlapping pixel counts on all 310 pushpin photos at both seeds. We checked reference areas on all 1,568 photos and reproduced the aggregate results with a separate evaluator. The other four products retained their earlier predictions. The full pipeline was not retrained from scratch.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-extensions "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_cell*.py' -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```

The option includes cell surfaces and leaves the original threshold control unchanged.
