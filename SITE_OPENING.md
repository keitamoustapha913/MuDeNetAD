# Finding exposed background in a damaged product

The [previous detector](SITE_SPAN_CONFIRMATION.md) correctly marked 1,428 pixels on damaged screw bag 009 in the first run. The annotation covers 5,008 pixels. Most of the missed area lay near the edge of the bag. Other photos showed similar openings with no warning at all. The background visible through a tear looks ordinary outside the bag. We need to learn both its appearance and where we expect the material to end.

## How the check works

1. Estimate an oriented rectangle around each sampled normal product. Take 128 examples from outside, 128 from inside and 128 from the darkest 1% of the interior. This deliberately includes shadows among the healthy interior samples. Use every sixth training photo. Decline collections with unreliable frames, insufficient sampling space or overlapping brightness ranges at the selected percentiles.
2. Fit a small neural classifier using color, intensity and two local averages. It learns to distinguish the exterior from the interior using the approximate labels above. A control uses the 99th percentile of exterior brightness directly.
3. For each of the four sides, scan inward for the first material. Start from the median position and refit a line three times using nearby observations. Starting with an ordinary least-squares line failed a simulated deep cut because every intact point fell outside the fitting tolerance.
4. Look for a connected patch of strong exterior evidence at least eight pixels inside the fitted outline. The area must exceed the maximum found on the sampled training photos and all normal validation photos. Keep any incoming warning larger than four times this area. This protects large inventory warnings but could hide a simultaneous tear.
5. Follow the connected opening up to the estimated edge, expand it by two pixels and apply the [rough edge network](SITE_RAGGED_EDGE.md) trained on simulated cuts. The brightness control gets the same expansion and network for a matched comparison.

Only screw bags qualified among the five products. No product names or supplied coordinates enter the decision. The method assumes a darker background around a roughly rectangular surface. The sampling distances, percentile test, area guard, connectivity and expansion are engineered. Test errors informed development.

## Results on 341 screw bags

Pairs give seeds 42 and 7. Both Dice columns are percentages. The mean gives each of the 82 damaged bags equal weight.

| Method | Pooled structural Dice | Mean structural Dice | Complete misses |
|---|---:|---:|---:|
| Incoming | 61.004 / 56.935 | 45.194 / 43.837 | 25 / 25 |
| Neural classifier with original rectangle | 59.455 / 55.675 | 45.045 / 43.684 | 26 / 26 |
| Brightness with refitted sides | 65.015 / 61.093 | 49.418 / 47.991 | 22 / 22 |
| Neural classifier with refitted sides | 64.866 / 60.922 | 49.519 / 48.075 | 21 / 21 |
| Neural classifier with expansion | 66.571 / 62.783 | 51.429 / 49.983 | 21 / 21 |
| Brightness with expansion and rough edges | 67.282 / 63.592 | 51.490 / 50.066 | 22 / 22 |
| Neural classifier with expansion and rough edges | **67.379 / 63.702** | **52.062 / 50.646** | **21 / 21** |

The original rectangle admitted a healthy patch of 1,344 pixels during calibration. Refitting sides lowered that maximum to 57 and 59 pixels for the classifier. The brightness control reached 206 pixels. Most of the improvement came from fitting the sides and growing the opening. The classifier recovered one additional damaged bag per run compared with brightness at matched growth settings.

All 15 changed predictions improved in each run. Four previously missed cases gained overlap. No healthy or logical prediction changed. The new outlines added 14,722 and 14,620 correctly marked pixels along with 4,159 and 4,326 false pixels. Removing any one bag left at least 5.26 and 5.59 percentage points of improvement in pooled structural Dice.

The audit reused upstream predictions, reloaded photos and refit the two networks. A repeat reproduced all per-photo counts for the six original comparisons. We added the matched brightness and rough edge control on the repeat. All seven comparisons passed class, annotation area and overlap bounds checks across 1,568 photos per seed. The other four products were unchanged. This retrospective replay does not establish transfer to new products.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --opening
python -m unittest discover -s tests -p test_site_opening.py
```
