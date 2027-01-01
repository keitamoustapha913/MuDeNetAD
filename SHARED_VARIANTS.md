# Can a small image patch predict the surrounding product?

In the [previous study](SHARED_CASING.md), the first run missed 21 of the 22 juice bottles with a recognizable fruit icon on the wrong liquid. Each part can look familiar in isolation. Those 22 photos account for 1,050,306 annotated pixels at working resolution.

## Learning the relationship

1. Reduce each image to one quarter of its working width and height. Center the foreground using its color difference from the border.
2. Cluster the first 96 healthy images using their average colors and Ward's method. A large jump between successive merge distances selects the number of groups. We require a ratio of at least three, and every group must contain at least 8% of the examples. The bottle images split into groups of 30, 33 and 33.
3. Compare the group averages at each location. Look for a small region of high variation inside the convex outline of a larger varying region. The algorithm found a patch around the fruit icon without receiving its coordinates.
4. Train a convolutional network to predict the group from this patch. Random shifts of up to two cells encourage tolerance to position changes. A second check searches the patch for the closest translated healthy example. Independently estimate the surrounding group from the median color error outside the crop at strongly varying locations.
5. Require all three estimates to agree on at least 95% of healthy validation photos. Decline unfamiliar examples when context error exceeds 1.25 times the largest healthy validation error or local matching error exceeds twice its validation maximum.

When the network and nearest example agree with each other and disagree with the surrounding group, highlight the region that varied across the training groups. Undo the centering shift before scoring. The region is a shared estimate. It cannot precisely follow a displaced sticker or varying liquid level in a particular photograph.

The design assumes a nested visual relationship, a fairly stable background and distinct global color groups. The group thresholds, mask construction and voting rule are engineered. Test failures influenced the design. These measurements describe the development benchmark.

## Bottle results

Each pair shows seeds 42 and 7. Both single-method controls keep the same grouping, validation checks and error limits. They differ in which local prediction can trigger a warning.

| Local predictor | Logical Dice | Logical overlap out of 142 | Combined Dice | Healthy alarms out of 94 |
|---|---:|---:|---:|---:|
| Previous | 49.148 / 53.012% | 68 / 74 | 49.579 / 52.671% | 6 / 6 |
| Network | 64.736 / 68.594% | 93 / 97 | 63.480 / 65.579% | 7 / 7 |
| Matching example | 68.026 / 71.661% | 89 / 95 | 66.359 / 69.265% | 6 / 6 |
| Agreement | 68.026 / 69.665% | 89 / 92 | 66.359 / 67.441% | 6 / 6 |

The experimental inspector uses agreement so a broad mask needs corroboration. The template control matched or exceeded it on pooled Dice. The study supports comparing the surrounding product with the small region. It does not show a benefit from requiring neural confirmation. Mean logical Dice per defective photo rose from 29.788 / 36.112% to 42.376 / 47.020%. Structural Dice remained 52.317 / 50.088%.

The first run still has 653,647 incorrectly marked or missed pixels on logical photos 051–087. These include displaced, exchanged and missing labels. A comparison that requires a recognizable local pattern cannot reliably handle its absence.

## Reproduction

The report refits the previous inspector for eligible collections and checks the earlier counts and pooled scores. The four collections that decline this check retain their archived scores. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_variants_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_variants_42.txt) · [Seed 7 report](shared_variants_7.txt)
