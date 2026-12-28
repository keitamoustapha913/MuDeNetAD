# Finding a smooth object next to a threaded part

After the [wave check](SITE_WAVE.md), thin metal objects could still escape detection. In photos 062, 064 and 081 long edges bracketed a bright smooth region. The previous network learned from repeating texture. Smooth surfaces offered little of that evidence.

## Training from normal images

Use the learned movement region and part radius to select candidate pairs of opposing edges. Train a small neural classifier on pairs from healthy photographs and pairs from artificial bright strips blended into healthy photographs. Vary their orientation, length, width, brightness and opacity. The classifier sees shared edge length, separation, brightness, and how much intensity changes along the strip.

Short reflections produced strong responses. Require parallel overlap longer than 2.5 learned radii. The score must exceed zero, the highest training score on healthy pairs and the highest eligible validation score. Replacing an existing warning also requires exceeding the lower quartile of synthetic scores. Large warnings are protected. Without the stronger replacement rule, seed 7 erased 836 correctly marked pixels in photo 037.

The edges sometimes bound only the central highlight. To recover the object, measure brightness across the strip, estimate each side relative to nearby background and follow the center toward both ends until it dims. These rules and the synthetic shape family were chosen during retrospective development.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled Dice includes healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 |
|---|---:|---:|---:|
| Previous | 58.33 / 58.65 | 46.11 / 48.77 | 22 / 20 |
| Central strip | 60.69 / 60.27 | 48.14 / 50.91 | 20 / 17 |
| Extend using brightness | 63.15 / 62.63 | 49.20 / 51.97 | 20 / 17 |

Both fits changed only the three motivating photos. For 062 the extended mask recovered 5,461 of 5,876 marked pixels. For 064 and 081 it recovered 1,887 of 2,151 and 1,114 of 1,161 respectively. Healthy and logical predictions stayed unchanged. Combined Dice reached 93.47% and 93.43%.

A second fit regenerated synthetic training examples and rescanned all 341 bags per seed. Both outputs matched the replay pixel for pixel in all 1,364 comparisons. Earlier predictions were cached. Reusing the other four products' counts, five-product pooled structural Dice reached 80.58% and 80.10%. Both runs missed 107 of 432 damaged photos and passed 12 of 15 product targets. The structural target is above 85% for each product. A subsequent full five-product run at 0e0f654 reproduced the per-photo pixel counts for all 1,568 photos at both seeds. The hashes of the complete strip_extent count records matched the replay for each seed. This comparison checks counts, not mask identity. It covers this checkpoint only. Blind testing remains necessary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --strips
python -m unittest tests.test_site_strip tests.test_site_thread
```
