# Can one part predict the other?

Two objects can look like a pair even if they have nothing to do with one another. The previous bridge discovery rule counted two separated shapes in at least 90% of a sample of healthy images and checked their separation against their width. It accepted every one of ten connector collections in which we deliberately broke the pairing between photographs.

## How the detector decides

The same procedure runs on every product. It sets aside every fifth normal training photo. On the remainder it finds regions where strong color recurs on a grid at one eighth resolution. The bridge detector needs two regions whose central 90% ranges of colored area overlap. Their centers determine the direction between them. The area check matters because two differently sized regions on bottles can be highly predictive of one another, too.

A small neural network sees the average and spread of the three colors in one region and predicts those six measurements in the other. We train it in both directions with shared weights. On the reserved photos, each direction must beat guessing the destination region's training average. This decision enables the downstream bridge checks for the entire collection. The predictor never receives a product name, a defect mask or a specified position.

## Results on healthy training data

For each of seeds 42, 7 and 13, the new discovery function returned exactly the earlier result on all five intact collections. Connectors returned a color cutoff of 102 and a horizontal axis. Bottles, boxes, bags and pins returned no pair. Rotating the downsampled photos 90 degrees changed the connector axis to vertical and kept the other four inactive. This tests discovery only.

The connector split had 288 fitting and 72 reserved photos. Each number below is the percentage reduction in mean squared prediction error relative to guessing the corresponding average.

| Predictor | First to second | Second to first | Shuffled collections accepted out of 10 |
|---|---:|---:|---:|
| Previous shape rule | — | — | 10 |
| Shared linear regression | 16.36% | 13.51% | 1 |
| Neural, seed 42 | 20.51% | 13.24% | 0 |
| Neural, seed 7 | 20.81% | 13.28% | 0 |
| Neural, seed 13 | 20.37% | 15.22% | 0 |

For each control we shifted the right halves cyclically by 1, 2, 3, 7, 11, 17, 29, 53, 71 or 101 photos before fitting. We reran the previous rule from commit f456a2c on full images split at column 320. The new comparison splits the equivalent 80-column grid at column 40. Every shuffled grid retained two candidate regions. The linear model accepted shift 3. In the weakest neural rejection, one direction was only 0.077 percentage points worse than guessing the mean.

These are collection-level controls. A shift can pair two compatible parts by chance. Shared lighting could also help prediction. The result does not establish wire connectivity or improve measured Dice. Individual frames still rely on engineered segmentation and span checks. This test was designed after examining the products and needs independent replication. The fresh localization run started before this change.

## Reproduce

Run from the repository root with the five dataset paths. The checker reads only train/good and prints the two fractional reductions for each fit.

```bash
python -m normal_parts.reciprocal_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_reciprocal tests.test_bridge tests.test_site_joint tests.test_site_gap tests.test_site_support
```
