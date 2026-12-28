# Finding faint insertions in a moving inventory

The [surplus review](SITE_SURPLUS.md) narrowed excessive warnings but still missed 25 of 82 damaged bags at both seeds. Several missed objects showed faint repeating ridges. A model trained to recognize bright components can overlook these.

## Training and calibration

We reused the repository's MobileWave network inside the standalone pipeline. The healthy inventory fit determines the region of movement and component radius. The network learns to segment artificial patches with varied direction, spacing, curvature, brightness and opacity in normal crops. The input combines intensity, local detail and contrast-normalized detail. The check runs only when the previous stages return an empty mask.

A candidate must exceed the maximum pooled network response in 60 healthy validation images. The original filter also required a candidate darker than the pooled interior median of 70. This rejected two correct warnings in the first run. Dropping the filter entirely added a false alarm on healthy bag 017 in the second run. We now compare each candidate's median intensity with the highest per-image interior median in validation, 84. This choice used benchmark feedback. The artificial patterns, search margin and mask growth rules are manually designed.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 55.85 / 55.44 | 43.11 / 44.40 | 25 / 25 | 13 / 14 |
| Pooled median | 56.42 / 56.38 | 44.20 / 46.29 | 24 / 23 | 13 / 14 |
| No brightness limit | 58.33 / 58.52 | 46.11 / 48.77 | 22 / 20 | 13 / 15 |
| Highest validation median | 58.33 / 58.65 | 46.11 / 48.77 | 22 / 20 | 13 / 14 |

Both fits recovered structural photos 049, 067 and 077. Seed 7 also recovered 059 and 076. For 067 the two fits identified 3,148 and 3,006 of 4,957 annotated pixels. Logical predictions and healthy predictions stayed unchanged with the final filter. Combined Dice reached 93.39% and 93.38%.

With cached upstream masks we checked all three options against separately calculated decisions on 341 photos per seed. The five-product replay reuses earlier counts for the other four products. Structural Dice reached 80.33% and 79.90%, with 109 and 110 complete misses in 432 damaged photos. Both runs still pass 12 of 15 product targets. The full pipeline needs a fresh evaluation and an independent blind test.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --wave-review
python -m unittest tests.test_site_wave tests.test_mobile_wave
```

## What did the network learn?

A separate process rediscovered the training region, refitted both neural networks and reproduced both parameter hashes and the exact validation response limits. We used the paired control in `normal_parts.wave_check.probe` with random seed 128 on the 60 validation photos. The control pastes an ellipse with stripes and then shuffles its pixels while preserving its shape and histogram. These are modified calibration images.

| Synthetic patch | Seed 42 overlap | Seed 7 overlap | Mean Dice (%) |
|---|---:|---:|---:|
| Striped | 60/60 | 60/60 | 88.80 / 88.93 |
| Shuffled | 46/60 | 19/60 | 68.64 / 26.42 |

The pooled-median and unrestricted variants gave identical control scores. The network responds more consistently to ordered stripes, though it also detects irregular inserted material. The size of that difference varies substantially between fits.
