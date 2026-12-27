# Learning which component warnings to trust

The [earlier neighborhood predictor](SITE_SURROUND.md) discarded the lowest quarter of healthy landmark scores when setting the confidence cutoff. A component can still be worth inspecting when its score is low. For example, on damaged breakfast box 065 the detector located three components with scores of 3.49, 2.64 and 2.60. The damaged area was on the middle-ranked component. Its score fell below the earlier 3.05 cutoff.

## Learning from false alarms on healthy products

We run the surface predictor on the healthy training photographs and mark which components exceed the maximum healthy validation response at any smoothing width. These warnings are false alarms by construction. The first pair of networks produced 14 such warnings across 1,053 training components. Eleven came from the weakest-ranked component.

A small neural network sees the landmark score and its rank within the photo, scaled from strongest to weakest. It learns to distinguish those 14 examples from the rest with equal weight on the two classes. Training uses no real defect masks. Equal class weighting means that the output is a decision score. It does not estimate the probability of a false alarm.

We constrain the weights so that worsening the rank or lowering the confidence cannot decrease the estimated risk. This encodes a human assumption. An unconstrained prototype sometimes treated very low scores as reliable. The network learns the boundary between accepted and rejected warnings. A comparison network receives only the confidence score.

The two surface pairs use seeds 42 and 7, then 13 and 31. Each has its own risk model. We keep the intersection of their predicted masks and fill only previously blank predictions. This replaces the earlier quartile filter, starting from the same pre-surface predictions. Both incoming runs share the new review.

## Which changes mattered?

| Method | Mean structural Dice per damaged box, run 42 | Run 7 | Complete misses, runs 42 / 7 |
|---|---:|---:|---:|
| Earlier fixed cutoff | 52.901% | 56.503% | 19 / 14 |
| Learned confidence alone, first pair | 52.901% | 56.503% | 19 / 14 |
| Confidence and rank, first pair | 53.245% | 56.503% | 18 / 14 |
| Confidence and rank, second pair | 53.477% | 56.510% | 18 / 14 |
| Both pairs agree on pixels | 53.460% | 56.498% | 18 / 14 |

On 065 the first pair marked 3,414 pixels, including 643 of the 746 damaged pixels. The intersection retained 344 of 598 predicted pixels inside the defect. Dice rose from 30.91% for the first proposal to 51.19% for the intersection. The second incoming run already had a warning on this photo and kept it.

The intersection also reduced overlap on 052 from 99 to 92 pixels. On 055 it removed 16 unmarked pixels in run 7. Mean structural Dice in that run fell by about 0.005 percentage points. Neither run changed any healthy or logical predictions. Only breakfast boxes qualified for this detector across the five products.

## Does the additional recovery persist with other training starts?

We repeated the surface fits with seeds 17 and 23, then 37 and 53. The first pair found 065, the second missed it, and their intersection lost that recovery. Both still found 034, 052, 055 and 058. Mean structural Dice on damaged boxes was 52.979% / 56.532%, with 19 / 14 complete misses. The extra experiment shares the same landmark detector and risk seeds. Its counts are stored separately and excluded from the main table.

This is a small retrospective improvement. The training warnings include photos used to fit the underlying predictor. Benchmark failures influenced the choices of features, network constraints and intersection. A blind test is still needed.

## Reproduction

The first command refits the component detectors, surface predictors and confidence models. The second checks archived counts against original annotations and evaluates sensitivity to removing one photograph.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_trust_check "${roots[@]}"
python -m normal_parts.site_trust_check --extra "${roots[@]}"
python -m normal_parts.site_trust_results "${roots[@]}"
```
