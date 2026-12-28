# When healthy-looking material is out of place

A piece of loose peel can look like the fruit it came from. A color check alone has little reason to flag it. We tested whether the distance to the nearest whole fruit helps explain the difference.

## What the system learns

The same procedure runs on each collection. It looks for multiple compartments and a recurring group of components concentrated in one of them. AreaNet learns centers from healthy photos. A spare candidate helps reject uncertain counts. If a normal center is too weak, a spare is too strong or a center lies outside the search area, the check skips the photo.

For each healthy training photo, we measure how far strongly colored pixels extend from the closest center. We use the median of the per-photo 98th percentiles. We also evaluate the 95th and 99th percentiles to see how much the result depends on this choice. Each version learns the largest connected patch beyond its distance limit across healthy training and validation photos.

At inspection time a larger patch can supply an outline. We replace the previous outline only when the new one has more than twice its area. This guards against replacing a broad inventory warning with a small patch. The percentiles, distance model and replacement rule are manual choices. The neural network supplies the component centers. The method can confuse an unusual healthy shape with damage or overlook a small defect close to the center.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories.

```bash
python -m normal_parts.site_excess_check "${roots[@]}"
python -m normal_parts.site_excess_results "${roots[@]}"
python -m unittest tests.test_site_excess
```

The first command refits the models and compares proposal counts with the archive. The second applies the decision to [prior counts](SITE_SILHOUETTE.md), verifies source annotation areas and recalculates scores. No previous masks are reconstructed. The test examples guided this experiment, so these results remain retrospective.

## Results for seeds 42 and 7

Only breakfast boxes qualified in either run. The 98th percentile gave distances of 92.56 and 93.11 pixels. The largest healthy patches covered 5,102 and 4,844 pixels.

| Photo | Previous Dice | New Dice |
|---|---:|---:|
| Box 010 | 35.89% / 35.04% | 93.85% / 93.72% |
| Box 017 | 0% / 0% | 67.27% / 66.93% |

These were the only changed predictions. Mean Dice across 90 damaged boxes rose from 61.05% and 61.87% to 62.44% and 63.27%. Complete misses fell from 13 and 11 to 12 and 10. The selected check preserved all logical predictions and healthy alarms.

| Distance percentile | Pooled box structural Dice | Additional healthy alarms |
|---|---:|---:|
| 95 | 88.70% / 88.00% | 0 / 1 |
| 98 | 88.96% / 88.34% | 0 / 0 |
| 99 | 88.93% / 88.31% | 0 / 0 |

The 95th percentile missed the improvement on 010 in the first run and flagged healthy box 071 in the second. The 99th percentile recovered less peel on 017. All three are retrospective comparisons. The area rule matters too. On 083 the 98th percentile proposed a patch with zero overlap in both runs. The previous larger outline remained in place.
