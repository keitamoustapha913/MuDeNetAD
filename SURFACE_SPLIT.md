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

## First comparison and scope of the correction

Both baseline retrainings matched the stored counts for all 275 photos.
The first three surface models also reproduced their original counts.
All 20 groups improved pooled and mean structural Dice over each baseline.
Every group recovered cut 059. On start 42, the first group increased
correct coverage from 314 to 4,340 pixels on 070 and from 1,091 to 2,283
on 048. The new group also improved both photos.

Ten of the groups added unrelated surface pixels to a large logical
warning on 067 in both baseline runs. This led to an additional area
limit. We now retain the old warning if the total proposed area exceeds
the number of pixels in one component crop, using the smallest field of
view learned by the three models. This is a retrospective rule. It only
limits area and does not guarantee that all pixels lie on one object.

The original comparison remains available with `python -m normal_parts.split_comparison`.
To test the bounded version from scratch, use the cache above and fresh
paths for the two live records.

```bash
python -m normal_parts.split_verify ROOT CACHE 42 42 7 13
python -m normal_parts.split_verify ROOT CACHE 7 31 17 23
python -m normal_parts.split_progress
```

## Two complete integrated retrainings

The bounded inspector reproduced all 550 expected binary masks byte for
byte. The two runs use different starts for the original detector and
disjoint sets of three surface models on the same photographs.

| Metric | Baseline 42 | Revised 42 | Baseline 7 | Revised 7 |
|---|---:|---:|---:|---:|
| Logical Dice | 86.70% | 86.70% | 86.16% | 86.16% |
| Structural Dice | 86.77% | 87.03% | 86.82% | 87.13% |
| Combined Dice | 86.77% | 86.83% | 86.37% | 86.45% |
| Mean structural Dice per damaged photo | 43.32% | 45.46% | 45.01% | 47.12% |
| Complete physical misses | 36 | 35 | 34 | 33 |
| Good photos flagged | 2 | 2 | 4 | 4 |

For the first run, paired resampling of whole photos produced a 95%
interval of +0.03 to +0.77 percentage points for the structural Dice
change, and +0.37 to +4.42 points for the mean. For the second run the
intervals were +0.02 to +0.97 and +0.24 to +4.55. The 5,000 resamples
exclude model selection and training uncertainty.

Across all 20 triplets the bounded rule improved mean and pooled structural
Dice against both baselines. One triplet also flagged good photo 023 on
both baselines. That additional false alarm reduced logical Dice slightly
because good photos count in that score. The groups overlap and the
evaluation is retrospective. The three extra surface fits add training
cost. Thirty-three to thirty-five physical misses remain.
