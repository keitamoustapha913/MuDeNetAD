# Finding thin objects that the earlier detector missed

A thin object often has two long edges. The [previous detector](SITE_STRAND.md) compared a pair of edges against a limit learned from individual edges. A strong single edge on a healthy product could set the limit so high that a real pair never triggered a warning.

We now measure the strongest pair on healthy training and validation photos for each collection. We also try weighting each pair by the neural outline along the middle 65 columns of its rotated crop. In each column we take the strongest pixel response. The tenth percentile of those responses measures whether most of the strip has support. The average provides a comparison. Each score has its own healthy maximum.

The new check only runs when earlier stages found nothing. The output named `pair_union` keeps the plain pair warning if present and otherwise tries the tenth-percentile score. It never merges two outlines.

## What changed on real photos?

We recalibrated on healthy examples and checked every previously empty prediction across five products. We reused archived counts for unchanged nonempty predictions. Only breakfast box 033 in seed 7 changed. The plain pair marked 269 pixels, including 262 of 787 defective pixels, for 49.62% Dice. Both weighted methods alone missed this example. The fallback added no further real detections. No new healthy warnings appeared. Seed 42 already had a prediction.

## What changed on simulated objects?

We inserted one strip into each of 575 healthy test images with random seed 23. This comparison isolates the strip detector and includes zero scores for misses. Each pair shows training seeds 42 and 7.

| Check | Photos with any overlap | Mean Dice (%) |
|---|---:|---:|
| Previous limit | 55 / 101 | 8.47 / 15.21 |
| Pair limit | 127 / 144 | 19.41 / 21.39 |
| Average support | 140 / 148 | 21.35 / 22.00 |
| Tenth percentile | 149 / 149 | 22.68 / 22.30 |

The weighted checks helped on simulations. Most simulated objects still went undetected. Real test failures informed development, so these results cannot establish performance on unseen products.

## Reproduction

Run the five collections in the order shown. Use the existing environment with the repository root on the Python path.

```bash
python -m unittest tests.test_site_thread_confidence
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --continuity-score
```

For the simulation initialize `rng = np.random.default_rng(23)` once before the product loop. After calibration use the following call for each root and stack the returned rows per seed. The first column is the previous detector followed by the four entries in `site_thread_confidence.NAMES`.

```python
rows = site_thread_confidence.insertion_scores(
    (read(p) for p in sorted((root / "test/good").glob("*.png"))),
    {s: line_models[s][root] for s in seeds}, strip_nets, pair_limits, rng
)
```
