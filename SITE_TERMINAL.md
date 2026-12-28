# Finding a changed head by following the shaft

On bag 026 the previous detector marked a small patch at the opposite end of the screw. On bag 035 it made no prediction. Both photos show a recognizably threaded shaft with an unusually wide head. A locator that expects the familiar bright head can lose its reference point precisely when the head changes.

## Learning from healthy objects

The experiment reuses the [mobile part detector](SITE_ROD.md). It estimates two common lengths from healthy images and uses the shorter one to normalize scale. It extracts candidates in both directions from elongated contours. Examples where several contours agree supply healthy aligned patches.

A convolutional classifier sees unchanged patches and synthetic examples made by widening, stretching and changing the contrast of one end. At inspection time the unchanged shaft must match the average healthy appearance. We require a bright end and a score above the maximum on the sampled healthy training and validation candidates. Only small or empty earlier predictions qualify.

Some unrelated bright objects still triggered the classifier. The second version also checks for bright material on both sides of the expected shaft. The crop proportions, shaft similarity, intensity and width checks, prior size limit and rectangular output are engineered. This experiment uses a learned score and a hand-designed outline. It does not learn arbitrary part geometry.

## Results on 341 bags

Each pair gives seeds 42 and 7. Pooled scores include healthy false positives.

| Decision | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 75.07 / 73.68 | 64.30 / 64.18 | 12 / 12 | 13 / 14 |
| Classifier with shaft and brightness checks | 73.94 / 74.27 | 64.43 / 65.38 | 12 / 11 | 16 / 14 |
| Also require widening on both sides | 76.07 / 74.71 | 66.31 / 66.20 | 10 / 10 | 13 / 14 |

Only two predictions changed in the final version in each run. Bag 026 gained 1,163 correctly localized pixels out of 1,416. Bag 035 gained 1,336 out of 1,545. All logical and healthy predictions were unchanged. This is limited evidence from two examples. The classifier alone introduced three new healthy alarms in seed 42 and displaced correct warnings on damaged bags.

Repeating training reproduced the network weights, score limit and both output masks on every bag for each seed. The replay uses cached earlier predictions and archived counts for the other four products. Inspection of benchmark failures informed development. An independent evaluation is still needed. The [progress report](FIVE_PRODUCT_PROGRESS.md) shows the remaining gap to the 85% structural target.

To run from the five extracted dataset roots and compare the two decisions, use

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --terminals
```

Compare `blend_neural`, `terminal_raw` and `terminal_wide`.

## Five-product verification

A fresh fit through `terminal_wide` at commit `70785ba` reproduced the archived counts on all 1,568 photos per seed. The interactive process initially had an older copy of the surface module loaded. After reloading it, the run reused the four newly fitted product groups, fitted the connector group and scored all five. It used no archived predictions for scoring.

For each seed the SHA-256 digest of `json.dumps(records[seed, "terminal_wide"], sort_keys=True).encode()` matched the replay. Each record includes the photo key, actual pixel count, overlap and predicted pixel count. These checks do not compare the positions of every pixel or cover subsequent changes.

| Seed | SHA-256 |
|---|---|
| 42 | `0abb956b7b804561da622839e0bc5e13878bb898b3a94db35bf8bc9ca7c5bb32` |
| 7 | `b0e4808d7e96e2af1e67fc8e594bb6f447b12ceb7f91f18379aed2c0fd291247` |
