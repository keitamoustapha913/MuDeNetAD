# What remains after accounting for the visible parts?

The [direction study](SHARED_DENSE_AXIS.md) left 17 / 18 physically damaged bags with no correctly marked pixel. Bag 068 alone accounted for 4,985 missed pixels in both runs. Two unfamiliar pieces of metal lay between the parts the neural networks had located. Neither became a candidate for the existing damage checks.

## Finding an object the locator skipped

Imagine crossing off each item on a packing list. The inspector now also examines what is left on the table.

1. Refit the compact part detector and the networks that locate the heads and estimate how far each shaft extends. Remove the areas they explain, along with a margin near the packaging boundary.
2. Compare the remaining grayscale image with a blurred copy. Connect nearby pixels that differ by more than ten brightness levels. Score each cluster by its number of sharp pixels times the fraction of the expanded cluster those pixels occupy. This downweights scattered reflections.
3. Add the two strongest scores. The sum must exceed every result from 96 healthy training and 60 healthy validation photos. A second cluster joins the warning if it scores more than half as much as the first. On 068 the two pieces together cleared the healthy limit. Neither piece did so alone.
4. Only review photos with no previous warning. This protects earlier predictions and also preserves mistakes. On 037 the second run already had a warning in the wrong place, so it missed a damaged bag the first run recovered.

## Which part should be highlighted?

The [outline check](normal_parts/shared_dense_unexplained.py) compares three choices. The broad outline keeps the expanded clusters. The closed outline bridges small gaps between sharp pixels and removes the expansion. The adaptive version keeps the broad outline for two strong clusters and normally uses the closed one for a single cluster.

When the network gives the second head a nonpositive score or predicts an unusually short shaft, a single elongated cluster gets another check. Measure its width in seven sections along its longest axis. A broad end suggests a damaged head that is still present. If both ends are narrow, estimate the missing region just beyond the slightly wider end. The outline size uses the scale from the part detector. The width rules and decision thresholds are hand-designed.

On bag 024, highlighting the entire remaining shaft scored about 8% Dice. Projecting the missing head from its end scored about 95%. On 026, even the adaptive outline reached only about 55%.

## Results

Pairs show seeds 42 and 7 on the same 341 bags. A hit means at least one pixel overlaps the annotated damage. Mean Dice gives every damaged photo equal weight. The [full report](shared_dense_unexplained.txt) includes the changed filenames.

| Method | Physical hits / 82 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 65 / 64 | 61.143 / 60.278% | 75.078 / 74.091% |
| Broad | 73 / 71 | 65.951 / 65.038% | 75.586 / 75.660% |
| Closed | 73 / 71 | 66.147 / 65.275% | 76.334 / 76.138% |
| Adaptive | 73 / 71 | 69.073 / 67.130% | 79.797 / 78.336% |

No logical or healthy prediction changed. Healthy alarms stayed at 1 / 2 of 122. The adaptive method reached 95.276 / 95.110% pooled combined Dice. Nine / eleven physical defects still had no overlap. Neither run meets the 85% structural target.

This is a retrospective screw-bag experiment on the mobile inventory branch. Benchmark errors guided the design. The learned part locations support a new engineered check, and generalization to other products is untested. The main five-product inspector is unchanged.

## Reproduce

Run from the repository root with the vision dependencies installed.

```sh
python -m normal_parts.shared_dense_unexplained_report .artifacts/cross/screw_bag \
  42 shared_dense_axis_42.txt.xz 7 shared_dense_axis_7.txt.xz
python -m unittest tests.test_shared_dense_unexplained
```
