# Finding a large object among small pieces

Breakfast boxes accounted for the six largest complete structural misses in the fresh comparison. On photo 004, a dark foreign object covers 13,863 annotated pixels. The surrounding compartment normally contains many smaller pieces, some of them just as dark. A pilot comparing local mean brightness with the darkest normal example failed to separate the object from normal variation.

## What the networks see

We reduce each image to one quarter of its width and height. At each position we describe color and texture using windows of 3, 7 and 15 cells. Texture includes brightness variation and fine detail. Cosine features encode position. No product label, compartment boundary or annotated defect enters the training examples.

Each step draws 512 examples from normal training photographs. The network distinguishes those examples from mismatches made by moving an appearance to a different position, exchanging texture measurements, changing brightness or changing texture strength. Two networks learn independently. The position-only control uses just the first corruption.

We average the two scores at each location. For each connected positive region we measure two quantities.

- **Total evidence** sums the positive scores in the region.
- **Local excess** compares the average positive score in a 15-cell window with the highest normal training value in the same window. We take the largest positive difference in the region.

We multiply these quantities for the same region and compare the largest product with its maximum on good validation photos. A large total alone missed 004 at both pairs of training starts. Local excess alone also warned on good photos.

## What rejected the false alarms?

On good breakfast box 099 the unexpected patch was at the edge of the image. Large changes near tray edges were common enough to obscure genuine changes in the food. We therefore also check how much of the usual texture is missing. At each location we compare brightness variation in a 15-cell window with the lowest normal training variation. We divide the shortfall by that normal minimum, floored at one gray level. We sum these fractions over connected areas and keep areas above the maximum normal validation sum.

On 004, using raw shortfalls gave 0.62 times the validation cutoff. With fractional shortfalls the score was 2.97 times the cutoff. The biggest raw shortfall on a validation image lay on the tray edge. The earlier neural warning on good box 099 had no qualifying texture loss.

We require more than half of the proposed neural region to overlap qualifying texture loss. For example, on good connector 112 the two proposals shared only 2,900 of the 25,768 neural pixels. A check for any overlap would have accepted this false alarm. Finally we expand the accepted outline by up to 15 image pixels, keeping connected colors within the 95th percentile of the original region's distance from its median color. The inspector only acts on previously empty predictions.

These design choices came from inspecting benchmark failures. The synthetic training task, hand-designed measurements, cutoffs and outline rule are still engineering assumptions. The comparison reuses earlier predictions. It does not establish blind generalization.

## Results

The new classifier was trained separately on all five normal collections with the same settings. We ran two pairs of starts across all five. Both altered just one previously silent photograph in each of the two main comparisons. The position-only control on breakfast boxes did not recover 004.

| Fresh screw-bag comparison | Structural Dice | Mean structural Dice per damaged photo | Complete misses | Good photos flagged |
|---|---:|---:|---:|---:|
| Previous inspector | 86.389% | 66.778% | 57 | 12 |
| Total evidence alone, starts 42 and 7 | 81.509% | 66.778% | 57 | 39 |
| Local excess alone | 82.060% | 66.928% | 56 | 61 |
| Product of both scores | 83.128% | 66.928% | 56 | 48 |
| Fractional texture loss alone | 86.240% | 66.912% | 56 | 23 |
| Any overlap, neural outline | 86.067% | 66.928% | 56 | 13 |
| Majority overlap and color expansion | 86.614% | 66.964% | 56 | 12 |
| Same procedure, starts 13 and 31 | 86.618% | 66.966% | 56 | 12 |

Starts 42 and 7 covered 10,792 of 13,863 marked pixels on 004 with 13,010 predicted. Starts 13 and 31 covered 11,458 with 14,341 predicted. Breakfast-box pooled structural Dice increased from 87.079% to 87.449% and 87.455% respectively. Mean structural Dice rose from 48.063% to 48.955% and 48.966%. The first screw-bag comparison moved from 86.462% structural Dice to 86.686% and 86.690%.

All 15 pooled goals still passed. The entire gain comes from one large defect. Thirty-one breakfast-box physical defects still have no overlap. Neither the neural predictions nor the statistical check alone reliably rejected normal images.

## Reproduction

The integrated class is `normal_parts.scale_coherence.CoherenceInspector`. The first Python command uses the archived counts. Each result line for a metric summary lists logical, structural and combined pooled Dice, mean structural Dice, complete physical misses, good-photo alarms, mean logical Dice and complete logical misses. The remaining commands run the tests and regenerate the measurements.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.scale_coherence_results
python -m unittest tests.test_scale_coherence tests.test_companion tests.test_local_hollow tests.test_path_shift tests.test_filament tests.test_attachment_extent
out=$(mktemp -d)
python -m normal_parts.scale_coherence_check "$out" .artifacts/cross/breakfast_box --control
python -m normal_parts.scale_coherence_check "$out" .artifacts/five/splicing_connectors ~/Downloads/juice_bottle .artifacts/five/pushpins .artifacts/cross/screw_bag
python -m normal_parts.scale_coherence_results "$out"
```
