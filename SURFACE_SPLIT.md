# Recovering damage on individual components

In the [five-product comparison](FIVE_PRODUCT_PROGRESS.md) the material
route missed 36 of 90 damaged breakfast boxes at start 42. The missed
regions total 91,437 pixels. Some show exposed tray or foreign food,
others show cuts and discoloration on individual pieces of fruit. This
experiment targets the latter. We inspected benchmark failures when
choosing the task. Training and threshold calibration use normal photos.

The landmark network discovers three centers in normal boxes. Around each
center we resample a crop using the estimated radius. We generate curved
splits in normal crops by shifting texture on opposite sides, varying
surface color and adding a shadow and highlight. The network predicts the
interior of the simulated split. Nearby displaced pixels remain context.
At inspection we average four rotated views and sum positive scores in
each connected region. Each component keeps its strongest region above
the highest normal validation score. No fruit positions enter the model.

## Why a single model is insufficient

Each of three starts recovered photo 059 when applied to silent predictions
from either of the two prior inspectors. Start 42 added two false alarms
to its matching baseline and start 7 also added two. Relaxing the limit
to the validation 97th percentile recovered 053 at start 42, but the
recovery did not replicate. Several proposals also covered a larger portion
of an already detected defect, which a silence-only rule cannot use.

## Agreement test

Before the repeat fits, we fixed the following comparison. All three
models must find a region somewhere on the photo. Keep connected regions
where at least two models agree. A region can extend an existing warning
only if it touches that warning. On an otherwise silent photo the region
must include at least one pixel supported by all three. We also evaluate
expansion alone. Existing warning pixels are always retained.

We use two prior starts (42 and 7) and two disjoint sets of surface starts
(42, 7, 13 and 31, 17, 23). We compare all 20 overlapping groups of three
from the six starts. The test photos are the same in all comparisons.

## Reproduction

Use the breakfast-box root and an empty cache directory. The first three
surface reports and the sparse comparison are generated at unused paths.
The cache command checks the original per-image pixel counts when a
reference is available.

```bash
for s in 42 7 13; do python -m normal_parts.surface_split "$s" ROOT; done
python -m normal_parts.surface_split_results
for s in 42 7; do python -m normal_parts.split_cache ROOT CACHE "$s" base; done
for s in 42 7 13 31 17 23; do python -m normal_parts.split_cache ROOT CACHE "$s" split; done
python -m normal_parts.split_comparison ROOT CACHE
python -m unittest tests.test_surface_split
```
