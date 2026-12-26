# Can the detector recognize when a training run is unreliable?

The [four-fit experiment](START_VOTES.md) found that different starts often mark different pixels on the same good bag. A simple vote treats a very different outline as equally reliable. We tested weighting each prediction by how much it agrees with the others on that photograph.

The shared inspector first learns a route from normal images. On the mobile route it fits the [detail inspector](PAIRED_DETAIL.md) six times. The other routes retain one fit. This costs about six times as much fitting and prediction work on the mobile route. The choice to apply the ensemble on this route is engineered.

## Six full fits

| Start | Logical Dice | Combined Dice | Structural Dice | Structural mean | Structural misses | Good alarms |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 96.60% | 96.34% | 83.39% | 73.96% | 8 | 5 |
| 7 | 96.32% | 96.09% | 83.69% | 76.95% | 4 | 6 |
| 13 | 95.64% | 95.34% | 79.04% | 70.94% | 9 | 8 |
| 31 | 85.99% | 85.78% | 72.16% | 64.32% | 15 | 12 |
| 17 | 95.47% | 95.11% | 74.48% | 70.54% | 8 | 9 |
| 23 | 96.15% | 95.71% | 70.99% | 63.69% | 15 | 16 |
| At least three votes | 96.72% | 96.48% | 84.79% | 76.16% | 5 | 3 |
| At least four votes | 96.62% | 96.38% | 84.42% | 73.53% | 8 | 3 |
| Weighted vote | 96.73% | 96.50% | **85.25%** | 76.36% | 5 | 3 |

All 20 possible three-fit majorities reached the logical and combined goals. Only the group containing 42, 7 and 31 exceeded 85% structural Dice, at 85.28%. We did not select that group. Trying to settle split votes by proximity to stronger agreement peaked at 84.94% in the spatial comparisons.

For each mask we take the median of its six intersection-over-union scores, including its comparison with itself. Identical empty masks agree completely. If every weight is zero we give all six equal weight. A pixel is marked when supporting masks carry at least 40% of total weight. The calculation uses predictions alone. The reference annotations were used in comparing rules. No neural network learned the weighting rule.

We evaluated thresholds from 40% through 60% in steps of five percentage points. At 50%, structural Dice reached 85.30% but the vote completely missed six damaged photos. We chose 40% because it retained the five-miss count and higher mean Dice. Mean agreement weights at 40% reached 84.80% pooled structural Dice. We also screened weighting only tied pixels. This is retrospective model selection.

## How strong is the result?

We compared the independent direct mask calculation with a reconstruction from the 64 possible patterns of six binary votes. The counts agreed on all 341 photos. The structural improvement over start 42 was 1.85 percentage points and over start 7 was 1.56 points. The respective paired 95% bootstrap intervals were +0.40 to +3.44 and +0.05 to +3.44 points. Relative to start 42, three complete misses were recovered. Relative to start 7, one defect was lost. Only 53.86% of 5,000 resampled test sets exceeded 85% with the weighted result. These intervals omit selection effects and variability from retraining.

## Reproduction

Use the screw bag directory as ROOT. MAIN contains starts 42 and 7. EXTRA contains 13, 31, 17 and 23. Generate the packed predictions as in PAIRED_DETAIL.md. The first two commands below read the tracked results. To regenerate the joint archive, pass ROOT MAIN EXTRA after --detail with the output path unoccupied. The spatial check regenerates normal_parts_spatial_votes.json.xz and also needs an unused output path.

```sh
python -m normal_parts.start_votes --detail
python -m normal_parts.agreement_weight
python -m normal_parts.agreement_check ROOT MAIN EXTRA
python -m normal_parts.spatial_votes ROOT MAIN EXTRA
python -m normal_parts.agreement_progress
python -m unittest tests.test_agreement_inspector
```

We fixed the 40% rule before evaluating a second group initialized with each start increased by 1,000. Run `python -m normal_parts.agreement_check ROOT SECOND SECOND 1000` for fresh masks in SECOND and `python -m normal_parts.agreement_progress --offset 1000` for the recorded comparison. This second group tests training stability on the same images. It cannot establish performance on unseen products.

## The fresh training group did not reproduce the structural pass

We added 1,000 to each training start and left the weighting rule unchanged. We reread all six packed masks per photograph. The independent direct calculation reproduced the histogram-based decision counts on all 341 images.

| Start | Logical Dice | Combined Dice | Structural Dice | Structural misses | Good alarms |
|---|---:|---:|---:|---:|---:|
| 1042 | 92.98% | 92.62% | 73.13% | 12 | 7 |
| 1007 | 96.20% | 95.81% | 73.92% | 13 | 9 |
| 1013 | 96.14% | 95.39% | 55.53% | 9 | 8 |
| 1031 | 96.24% | 94.82% | 46.65% | 14 | 11 |
| 1017 | 94.37% | 93.98% | 73.25% | 12 | 9 |
| 1023 | 96.48% | 96.05% | 73.42% | 11 | 6 |
| Weighted vote | 96.58% | 96.23% | **78.04%** | 7 | 5 |

Mean structural Dice per damaged photo was 73.54%. The vote helped compared with every individual fit in the second group, but several fits made the same mistake. On damaged bag 076 the vote marked 4,985 unrelated pixels and missed the defect. On good bag 068 it flagged 3,696 pixels. On damaged bag 075 the number of correctly highlighted pixels fell from 9,073 to 4,013.

## All six-fit groups from the twelve starts

We reloaded 4,092 predictions and recorded the joint pattern of twelve decisions at every pixel. We checked both six-bit projections against the previously saved histograms and matched the two direct group results. We then evaluated all 924 subsets of size six. They overlap and are not independent trials.

| Metric | Minimum | Median | Maximum | Groups passing |
|---|---:|---:|---:|---:|
| Logical Dice | 96.42% | 96.64% | 96.77% | 924/924 |
| Combined Dice | 96.09% | 96.36% | 96.53% | 924/924 |
| Structural Dice | 74.78% | 82.16% | 85.69% | 29/924 |

None of the 462 partitions into two disjoint groups produced two structural passes. A single vote over all twelve fits reached 84.39% structural Dice with seven complete misses. The first six-run pass is a development result. Consistent attainment of the structural target remains open.

Run `python -m normal_parts.agreement_stability` to audit the joint archive. To generate it from scratch, supply ROOT MAIN EXTRA SECOND in that order with an unused path for normal_parts_twelve_votes.json.xz.

## Can a neural density model reduce shared false alarms?

Measured by the standard deviation of wrong pixel counts across the 924 subsets, the most unstable cases were damaged bag 076, good bag 068 and damaged bag 075. They varied by about 2,332, 1,778 and 1,690 pixels respectively. The detector sometimes marked a healthy metal part, a packaging fold or an incomplete outline.

We trained [PatchDensity](normal_parts/patch_density.py) on normal bag photographs at start 42. For each of the twelve masks we measured the mean, 90th percentile and maximum negative log density over its area at three smoothing scales. We adjusted agreement weights relative to the median among nonempty predictions using the typical validation peak for scaling. We compared two positive strengths and a negative control.

None of 27 variants passed the structural goal on the second group. Its highest structural result, 79.12%, came with a decline to 84.88% in the first group and six false alarms in the second. On 076 the wrong metal-part mask had a higher peak than the partial defect. A high score within a warning cannot tell us whether its entire extent is correct. We excluded this check.

Run `python -m normal_parts.agreement_density_results` for the table. To refit, run `python -m normal_parts.agreement_density 42 ROOT MAIN EXTRA SECOND` with a fresh output path for normal_parts_agreement_density_42.json.xz.

## Verification across all five products

We ran `python -m normal_parts.agreement_fit ROOT 42 DIRECTORY/PRODUCT.json.xz` for each of the four other products. PRODUCT is the directory name used to label the output file. The inspector receives only normal training and validation arrays and the seed. The inferred routes were context for juice bottles and splicing connectors, material for breakfast boxes and repeated for pushpins. Each required one fit. All 1,227 test images matched the archived counts. For screw bags we separately fitted the six mobile models and used the same vote function on their packed predictions.

Run `python -m normal_parts.agreement_progress --verify DIRECTORY` and repeat with `--offset 1000`. The latter changes only the screw-bag group. These comparisons passed 15 and 14 product-specific pooled targets respectively. The [progress table](FIVE_PRODUCT_PROGRESS.md) includes complete misses and per-image structural performance. The second comparison tests sensitivity to initialization, with the same benchmark used for development throughout.

### How much could better selection recover?

Run `python -m normal_parts.proposal_bound` on the saved joint pixel counts.
This diagnostic gives a hypothetical selector the answer key, including on good
photos. It maximizes pooled structural Dice directly. For a proposed Dice ratio
n/d, each photo independently chooses the mask maximizing twice its correct
pixel count times d minus its predicted size times n. The maximizing ratio
is exact when repeating that step gives no further increase.

| Allowed selection | First six | Fresh six | Groups that could exceed 85% |
|---|---:|---:|---:|
| One existing mask per photo | 87.08% | 85.19% | 914/924 |
| One mask or no warning | 87.33% | 85.47% | 917/924 |
| Any subset of pixels covered by at least one mask | 93.99% | 93.00% | 924/924 |

The last row retains every covered defect pixel and removes every false alarm.
These are upper bounds. None can be used as a detector. The small margin for
whole-mask selection on the fresh group motivates testing local evidence
within proposed regions. Even perfect filtering cannot recover damage that
every model missed.

### Can a neural damage map resolve disputed pixels?

We trained SurfaceNet on normal crops with synthetic color changes, displaced
texture and blur. We averaged predictions over the original and a half turn,
then calibrated pixel scores on untouched normal validation photos. All
variants preserve the six models' unanimous pixels. The two groups use the
same fitted neural map for each of three training starts (42, 7 and 13).

| Rule on disputed pixels | First structural Dice | Fresh structural Dice |
|---|---:|---:|
| Original vote | 85.25% | 78.04% |
| Add above the 99.9th percentile | 83.88–84.78% | 77.52–77.89% |
| Remove at or below the median | 84.96–85.15% | 77.57–77.83% |
| Both edits | 83.58–84.68% | 77.23–77.42% |
| Use only the 95th percentile cutoff | 71.50–74.02% | 68.34–69.45% |

Adding rare pixels reduced complete physical misses in the fresh group from
seven to five or six, but flagged 10–13 good bags instead of five. Trimming
also cut first-group logical Dice from 96.73% to 91.80–93.87%. Physical
appearance alone is weak evidence for removing a logical warning. None of
these changes entered the shared detector.

Run `python -m normal_parts.local_ballot_results` to check the original vote
against the joint counts, bound the edited pixel counts by the unanimous
regions, and reproduce the scores. Regeneration uses the three packed mask
directories described above, in the same order as the joint-mask audit.

```bash
for seed in 42 7 13; do
  python -m normal_parts.local_ballot "$seed" .artifacts/cross/screw_bag \
    .artifacts/five/run91{5,6,7}/screw_bag
done
```

### Where did unstable warnings first appear?

We retrained three individual fits (42, 1007, 1017) and recorded changed
masks in the order that nested prediction calls returned. All 1,023 final
masks matched the packed predictions byte for byte. Run
`python -m normal_parts.stage_trace_results` to verify the final counts
against the joint histograms and rank photos by the range in wrong pixels.
A nested lookup can return a mask just to check another decision. The list
alone does not prove that every intermediate mask replaced the active one.

| Photo | Observation |
|---|---|
| Damaged 075 | Fit 42 reached 8,215 correct pixels at radial refinement. Fit 1007 began with 771 unrelated inventory pixels and never recovered. |
| Damaged 076 | Fits 1007 and 1017 already marked over 4,900 wrong pixels in the inventory step. Fit 42 returned an empty mask. All three missed the damage. |
| Good 068 | All three inventory masks were empty. Joint composition then added false warnings in both fresh fits. |
| Damaged 020, 029, 031 and 054 | Fit 1017 had 625, 199, 883 and 840 correct pixels before landmark review. The review replaced each warning with a disjoint region. All four final masks had zero overlap. |

Landmark review also recovered real damage on 026 in fit 1017 and 037 in
fit 42. The review accepts a larger disjoint endpoint when unexplained area
exceeds the normal validation maximum. A larger area alone cannot establish
that the earlier warning was wrong. This motivates testing whether the
earlier warning also has independent support away from the inventory mask.

To regenerate, run `python -m normal_parts.stage_trace SEED ROOT CACHE OUT`
for each start with the corresponding packed cache. Use an existing empty
output directory. Then run `python -m normal_parts.stage_trace_results OUT`
in a checkout without the combined trace file.

### Does preserving independent surface warnings help?

We tested a change inside landmark review. When a proposed endpoint would
replace a nonempty warning, keep the earlier warning if it has no pixel in
common with the inventory prediction. This uses only model predictions.
Later stages still run on the chosen mask. All twelve fits reproduced the
original packed masks on all 341 photos each before scoring the changes.

| Training start | Structural Dice before → after | Complete physical misses before → after |
|---|---:|---:|
| 17 | 74.48% → 76.38% | 8 → 6 |
| 23 | 70.99% → 72.86% | 15 → 13 |
| 1031 | 46.65% → 48.06% | 14 → 11 |
| 1017 | 73.25% → 75.42% | 12 → 9 |

The other eight fits were unchanged. The ten recoveries across fits came
from just three distinct damaged photos (020, 029, 054). Correcting 031
remains difficult because the earlier warning overlaps the inventory mask.

Direct voting on the revised packed masks and a separate recount from joint
histograms agreed. Both original groups already covered those three defects.
On good photo 094, reducing a false warning in one fit increased agreement
on the wrong location, adding 383 false pixels to the fresh group's vote.
Its good-photo alarms rose from five to six. Structural Dice dropped from
78.04% to 77.94% in the fresh group and from 85.25% to 85.22% in the first.

Across all 924 overlapping groups, structural Dice improved in 292, stayed
equal in 31 and fell in 601. The median rose from 82.16% to 82.55%, but
only 26 groups passed, down from 29. All groups still passed logical and
combined Dice. The shared detector keeps the original decision. Individual
improvements do not guarantee that the resulting errors are independent.

Run `python -m normal_parts.independent_results` for the paired comparison.
The tracked update contains new joint histograms only for affected photos.
To regenerate, run `python -m normal_parts.independent_warning SEED ROOT CACHE OUT`
once per start with its packed cache, then run the following command with
the update file absent and OUT pointing to the directory of twelve edits.

```bash
python -m normal_parts.independent_results .artifacts/cross/screw_bag \
  .artifacts/five/run91{5,6,7}/screw_bag "$OUT"
```

### Does recognizing rotated parts improve the vote?

We trained a small convolutional network on pairs of rotated crops of normal
photographs. Each crop had to retrieve its partner from a batch. We stored
32,768 normal training embeddings in memory and used 16,384 normal validation
crops to calibrate nearest-neighbor distance. No product names or locations
enter this training task. Retrieving the same crop in a new orientation is
easier than recognizing a different instance of the same component.

For each mask we sampled every eighth pixel along both axes. With n samples
and h distances above the normal 99th percentile, we multiplied its existing
vote weight by the square root of (h + 1) / (0.01 n + 1), bounded to 0.5–2.
A mask with no samples keeps its original weight. Even strong evidence
cannot change a zero agreement weight under this rule.

| Encoder start | Rotated matches / 512 | First structural Dice | Fresh structural Dice | Median over 924 groups | Groups above 85% | Fresh misses |
|---|---:|---:|---:|---:|---:|---:|
| Original vote | — | 85.25% | 78.04% | 82.16% | 29 | 7 |
| 42 | 495 | 85.25% | 78.54% | 82.62% | 35 | 8 |
| 7 | 491 | 85.24% | 78.00% | 82.43% | 42 | 7 |
| 13 | 491 | 85.36% | 78.10% | 82.59% | 34 | 7 |
| 31 | 485 | 85.21% | 78.45% | 81.99% | 23 | 8 |
| 17 | 496 | 85.27% | 78.46% | 82.63% | 34 | 8 |
| 23 | 497 | 85.34% | 78.55% | 82.31% | 27 | 7 |

We screened three distance cutoffs and three weighting strengths including
an inverted control on the first three starts. We fixed the rule above for
the last three. All six reuse the same twelve detector fits and photos.
All 924 groups passed logical and combined Dice each time. The median
structural gain did not replicate on start 31. Rejecting weakly supported
masks outright also increased misses. The shared detector remains unchanged.

Run `python -m normal_parts.rotation_check` to reproduce the table. Passing
ROOT MAIN EXTRA SECOND also checks sampled areas and compares decisions
on the packed masks against the joint histograms (4,092 matched). To refit
each encoder use `python -m normal_parts.rotation_memory SEED ROOT MAIN EXTRA SECOND`
with its output path unoccupied. Run `python -m normal_parts.rotation_results all`
for the initial screen and `python -m normal_parts.rotation_veto` for the
two-group rejection comparison.

### Translation reliability protocol

Before seeing the shift results, we fixed a one-pixel shift right and up,
with reflected image boundaries. We invert it for comparison and discard
the unobserved border. Each fit processes the same 60 normal validation
photos twice. These are calibration photos already used by the detector.
The probe also shifts each test photo and records predicted areas and
intersection with the original prediction. It rereads all original areas
and spot checks every tenth original mask byte for byte during retraining.

We compare the original vote with weights of 1 / sqrt(1 + x) for five
normal validation statistics. They are the original and shifted alarm
counts, original and shifted total predicted areas, and total pixels that
changed. The separate per-photo weight is 0.1 + 0.9 times the smoothed
intersection over union, adding one to both intersection and union. We
also test its product with the shifted alarm count weight and the inverse
per-photo weight as a control. Each weight uses one detector's own
predictions. Only the original masks contribute pixels to the final vote.

### Translation results on twelve retrained detectors

Every fit flagged more normal validation photos after the shift. Across
the same 60 photos evaluated twelve times, alarm counts rose from 50 to 93
out of 720. A single validation photo (zero-based index 19) accounted for
all original warnings larger than 20,000 pixels. Total warning area on
calibration data is therefore a fragile measure of overall reliability.

| Weight | First structural Dice | Fresh structural Dice | Median over 924 groups | Groups above 85% | Fresh misses |
|---|---:|---:|---:|---:|---:|
| Original vote | 85.25% | 78.04% | 82.16% | 29 | 7 |
| Normal alarm count | 85.27% | 78.30% | 82.13% | 24 | 8 |
| Shifted alarm count | 85.19% | 77.89% | 82.16% | 26 | 8 |
| Normal warning area | 84.42% | 78.24% | 81.60% | 8 | 8 |
| Shifted warning area | 84.69% | 78.39% | 82.13% | 35 | 8 |
| Changed validation pixels | 84.74% | 77.82% | 82.27% | 1 | 11 |
| Per-photo stability | 85.23% | 79.10% | 82.39% | 39 | 8 |
| Stability and shifted alarm count | 85.13% | 78.98% | 82.53% | 37 | 8 |
| Inverse stability control | 84.91% | 78.28% | 80.77% | 1 | 7 |

Logical and combined targets passed for every group and weighting rule.
Per-photo stability reduced fresh good-photo alarms from five to four,
but mean structural Dice fell from 73.54% to 72.94%. We kept the original
detector. The six-run groups overlap and all variants use the same test data.

On good photo 092 all three nonempty fresh warnings disappeared after the
shift. On good photo 068 all five nonempty fresh warnings persisted. On
damaged photo 076, start 1007 marked 5,003 unrelated pixels and retained
4,944 of those pixels after the shift. A stable mistake can still receive
a strong vote. This distinguishes sensitivity to sampling from errors in
recognizing the component itself.

Run `python -m normal_parts.shift_results` to validate the overlap counts
and reproduce the comparison. Regeneration requires one run of
`python -m normal_parts.shift_probe SEED ROOT CACHE OUT` per training start
using its original packed cache. Then run `python -m normal_parts.shift_results OUT`
with the combined output path unoccupied.

### Why was a healthy component flagged on damaged bag 076?

We isolated the inventory decision for starts 42, 1007 and 1017. We checked
the original truth, hit and predicted counts on all 852 photos where
DualInventory was the first recorded return across those fits. The trace
does not identify the initial inventory mask when another nested call
returns first. Run `python -m normal_parts.inventory_source_results` for
the comparison and counts by decision type.

The first two landmarks on 076 yielded lengths 80 and 55 for start 1007
and 55 and 81 for start 1017, close to the expected pairs of 54 and 80,
and 55 and 80 respectively. Both fits also found a third landmark near
the far end of the long screw. Visual inspection confirmed it belonged
to that same screw. The surplus check counted the two ends as separate
parts. Its 4,946 and 4,925 predicted pixels had zero overlap with the dark
foreign screw. Start 42 issued no inventory alarm. On good bag 068 all
three inventory stages were silent, so this explanation cannot account
for that false alarm.

To test a correction, we estimate the fraction of the smaller projected
component covered by the larger one for each pair of landmarks. We learn
the maximum on normal validation pairs. When a surplus hypothesis exceeds
that limit, we drop the surplus decision and let the existing length and
surface checks continue. The overlap calculation is engineered. Component
templates, locations, lengths and the overlap limit come from normal images.
We check whether this preserves genuine extra parts, including the eleven
logical surplus cases per traced fit.

Regenerate the inventory records with `python -m normal_parts.inventory_source SEED ROOT OUT`
and `python -m normal_parts.inventory_source_results OUT`. For the full trial
run `python -m normal_parts.distinct_parts SEED ROOT CACHE OUT` per detector
start and `python -m normal_parts.distinct_results ROOT MAIN EXTRA SECOND OUT`
to verify edited masks and recompute the joint counts. Use fresh output
paths for regeneration.

### Recovering a texture warning lost in the final vote

We retrained the [dim texture network](DIM_REPETITION.md) at all twelve
starts. It finds repeating texture darker than normal and requires support
across rotated views. Five of 341 photos received at least one proposal.
The standalone fits used the same training procedure as the corresponding
stage of the full inspector. We combined their masks with the twelve saved
full predictions. This is a replay of the combination, not a new end-to-end
evaluation of the wrapper.

When the texture mask and the original vote overlap, we keep the vote.
When they are disjoint, we tested replacing the vote with a nonempty
texture mask. We varied the number of texture models required at each pixel.

| Confirmations | First structural Dice | Fresh structural Dice | Median over 924 groups | Groups improved / worse | Groups above 85% |
|---|---:|---:|---:|---:|---:|
| Original vote | 85.25% | 78.04% | 82.16% | 0 / 0 | 29 |
| One | 85.25% | 78.26% | 82.29% | 457 / 383 | 26 |
| Two | 85.25% | 78.04% | 82.55% | 420 / 0 | 35 |
| Three | 85.25% | 78.04% | 82.16% | 0 / 0 | 29 |
| One or two based on agreement | 85.25% | 79.60% | 82.76% | 628 / 0 | 36 |

One confirmation erased a correct warning on damaged photo 007. We then
required two confirmations whenever more than half of the full masks have
IoU above 0.5 with the vote. Otherwise one suffices. This retrospective rule
preserved 007 and recovered 760 of 1,552 defect pixels on 076 in the fresh
group, replacing 4,985 unrelated pixels with an 831-pixel warning. Mean
structural Dice rose from 73.54% to 74.31% and complete misses fell from
seven to six. No good photo or logical prediction changed.

**All 628 gains come from photo 076.** The groups overlap. We have evidence
of a specific recovery and still need independent examples. BranchInspector
is experimental. The default inspector remains unchanged.

Run `python -m normal_parts.branch_results` for the comparison. To regenerate,
run `python -m normal_parts.branch_vote ROOT OUT 42 7 13 31 17 23 1042 1007 1013 1031 1017 1023`
and `python -m normal_parts.branch_results ROOT MAIN EXTRA SECOND OUT` with
unused output paths. The latter checks all four rules against direct masks
for both original groups on every photo with a texture proposal.

### Outcome of the duplicate-landmark correction

All twelve retrained inspectors reproduced their original packed predictions
for 341 photos each. When the overlap test intervened, we ran the remaining
pipeline both ways. It intervened on damaged bag 031 in twelve fits and 076
in six. The independent direct vote matched the joint recount for both groups.

| Structural result | Original first | Revised first | Original fresh | Revised fresh |
|---|---:|---:|---:|---:|
| Pooled Dice | 85.25% | 85.18% | 78.04% | 78.94% |
| Mean per damaged photo | 76.36% | 76.24% | 73.54% | 73.44% |
| Complete misses | 5 | 5 | 7 | 7 |

On 076 the fresh group reduced 4,985 wrong pixels to 1,250 but still
missed the dark screw. On 031 correct coverage fell from 883 pixels to
714 in the first group and 715 in the fresh group. Across 924 groups
structural Dice improved in 252 and declined in 598. Only 26 passed the
structural target. Logical results were unchanged throughout. We excluded
this correction. The separate texture experiment recovered correct pixels
on 076 without losing coverage on 031.

Run `python -m normal_parts.distinct_results` for the overlap thresholds,
affected photos, per-fit scores and group comparison.

## Can a large opening recover a partially highlighted part?

On screw-bag structural photo 075, the fresh group covered 4,013 of
9,439 marked pixels. We tested whether a separate scan could find the
whole part. The scan scores each opening by its inscribed radius capped
at the radius of a circle with the same area, multiplied by the neural
center confidence. It traces the inner and outer edges of the strongest
candidate if its score exceeds every normal training and validation score.

| Start | Validation maximum | Training maximum | Highest test score | Photos above validation maximum | Good photos among them |
|---|---:|---:|---:|---:|---:|
| 42 | 19.95 | 30.08 | 29.03 | 7 | 4 |
| 7 | 20.46 | 30.63 | 29.98 | 7 | 4 |
| 13 | 20.08 | 30.16 | 29.27 | 6 | 4 |

Across all 341 photos per start, no candidate cleared both limits.
Even the lower validation limit missed 075 in every run and flagged
four good bags each time. Size and center confidence alone failed to
separate this part from normal openings. The scan remains an experiment
and changes none of the reported five-product predictions.

To repeat, create an empty output directory and run
`python -m normal_parts.large_opening SEED SCREW_BAG_ROOT OUTPUT_DIR`
for each start. The compressed records contain both limits in validation,
training order and the scores and masks above the lower limit.

## Completing an existing warning after voting

The independent size scan confused gaps between parts with real openings.
We changed the question. Once the group has highlighted part of an object,
can we follow its edges to recover the rest?

The experimental `CompletedInspector` keeps the shared selector and applies
this step only on the mobile route. It learns the maximum equivalent radius
among recurring training openings and trains the radial classifier on
normal centers and displaced copies. For larger openings with classifier
confidence above 0.5, it traces both edges. A candidate must cover more
than half of the existing warning and exceed one third intersection over
union. The best overlap can extend the mask. Empty votes stay empty.
These overlap rules are engineered and were developed on the known benchmark.

On structural photo 075 the fresh group's correct pixels rose from 4,013
to 8,317 of 9,439. Incorrect pixels rose from 1,005 to 1,106. The first
group stayed unchanged. Across 341 photos, only 063 and 075 changed in
any of the 924 overlapping six-fit combinations. Training the center
classifier at 42 and 1042 produced byte-identical compressed count changes.

| Screw-bag structural measure | Before | After |
|---|---:|---:|
| First six fits | 85.25% | 85.25% |
| Fresh six fits | 79.60% | 81.26% |
| Fresh mean per damaged image | 74.31% | 74.71% |
| Median across combinations | 82.76% | 82.84% |
| Combinations above 85% | 36 | 36 |

188 combinations improved and none regressed in pooled structural Dice.
The two main groups still missed five and six physical defects respectively.
This helps partial warnings but cannot recover an absent warning.

Run `python -m normal_parts.consensus_band_results normal_parts_consensus_band.json.xz`
to replay the count changes. To regenerate from packed predictions use
a new output path followed by the training seed, screw-bag root, the
three screw-bag mask folders from runs 915, 916 and 917, and the texture
folder from run 923. The evaluator checks the twelve input masks against
their joint pixel counts, groups identical vote decisions, and verifies
direct predictions for the two main groups on candidate photos. It skips
bands where even the union of all inputs cannot exceed the overlap gate.
Ground truth is used for accounting only. This is a replay of saved base
predictions, not a fresh training of all upstream models.
