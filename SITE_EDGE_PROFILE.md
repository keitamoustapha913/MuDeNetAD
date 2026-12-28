# What does a thin-object detector need to see during training?

Earlier checks relied on a second nearby edge, a hand-designed rule. That can discard a real warning when the background obscures one side. We tested whether a shared neural classifier could start an outline from one edge.

The experiment samples 32 locations along a detected line and 21 positions across it. Each cross section records color, variation along the edge, changes between neighboring samples and length. A small neural network learns which profiles distinguish ordinary surfaces from [synthetic strips](SITE_THREAD.md). Training batches give each product equal weight among ordinary edges. The network receives neither product names nor coordinates. Line extraction, sampling geometry, synthetic examples and the final outline procedure remain engineered.

## Test on the same 575 simulated insertions

We drew one strip on each healthy test photo with sampling seed 23. The two numbers in each cell use training seeds 42 and 7. A selected edge counts as aligned only when it satisfies the same distance, direction and endpoint checks used to label synthetic training edges. A blank prediction counts as a miss. All three conditions set the alarm limit using the strongest healthy response from the target collection's training and validation photos.

| What the classifier saw during fitting | Aligned edges out of 575 | Extra alarms on previously clear healthy photos |
|---|---:|---:|
| Four other products only | 197 / 150 | 8 / 10 |
| Four other products plus unchanged target photos | 415 / 387 | 1 / 2 |
| All five products including simulated strips on each | 462 / 403 | 1 / 2 |

The biggest gain came from seeing ordinary edges on the target product. The second condition never used a simulated defect on that product during fitting. This supports adapting to healthy examples of each new product. Even the first condition uses target data for calibration. It cannot establish generalization without seeing the new product.

For pixel localization we passed the winning edge to the existing trace and [outline model](SITE_STRAND.md), both with all five products available. Some outlines touched the synthetic strip even when the selected edge failed the stricter alignment check.

| Product | Photos | Outlines with overlap | Mean Dice including misses (%) |
|---|---:|---:|---:|
| Juice bottle | 94 | 89 / 69 | 81.29 / 63.14 |
| Breakfast box | 102 | 86 / 78 | 64.25 / 58.65 |
| Screw bag | 122 | 110 / 97 | 73.66 / 65.71 |
| Pushpins | 138 | 124 / 116 | 75.76 / 69.25 |
| Splicing connectors | 119 | 55 / 44 | 38.50 / 29.47 |
| All | 575 | 464 / 404 | 66.47 / 57.39 |

The [earlier continuity check](SITE_THREAD_CONFIDENCE.md) scored 22.68% and 22.30% on the same simulation. The new comparison changes both the representation and the decision about whether a second edge is required. It does not isolate either change.

## Real-photo decision

We checked the previously empty predictions from the five-product replay. None of the three variants recovered any additional real damage. The two transfer variants each flagged bottle 009 once, but both outlines had zero overlap with the actual defect. The table counts only additional healthy warnings where the previous pipeline was silent. Counting all 575 healthy photographs independently gave the same alarm counts.

We also checked whether the line detector proposed a useful edge at all. Of 34 and 36 physical misses, 33 and 35 had empty masks eligible for this fallback. We sampled 25 points on every proposed segment. Only 12 and 14 photos had any segment with at least 75% of its samples inside the annotated damage expanded by two pixels in each direction. The highest-scoring segment met that criterion only on breakfast box 006 in each run. No qualifying segment scored above zero. This retrospective diagnostic uses annotations only to analyze failures. It points toward learning region proposals that can cover irregular defects without relying on straight edges.

The main detector remains unchanged. The simulations reward finding the same family of artificial strips used in training. Real foreign objects can differ in shape, material and contrast. Test failures informed this investigation.

A separate run from the source photographs reproduced every pooled and excluded-product row for both seeds. That run began before the healthy-only comparison was added.

## Reproduction

Run in the stated collection order because the simulated examples share one random stream.

```bash
python -m normal_parts.site_edge_profile_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_site_edge_profile
```
