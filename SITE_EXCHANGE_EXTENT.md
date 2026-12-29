# Which member of a repeated pair is wrong?

When two long screws appear together, either could be the one that should have been short. The same ambiguity occurs with two short screws. The [earlier strip classifier](SITE_SPAN_EDIT.md) received a positive training label only for the member we had changed. It could assign most of the warning to one member. The projection also used a thin section of the median brightness template, leaving the sides of many shafts outside the warning.

## Training on both possible explanations

The [exchange model](normal_parts/site_exchange_extent.py) uses the [filtered healthy length pairs](SITE_JOINT_COMPLETION.md) measured on normal validation images. These photos participate in fitting. We train the existing strip architecture for 600 batches. One third of examples keep both members, one third shorten a member below the observed range and one third substitute the other length from an independently drawn pair. Only substitutions receive a positive target. Both members then receive the interval between the original short and long ends. We average their predicted probabilities and project the span from the first to last position above 50% along both axes.

The experimental review only considers nonempty predictions whose area still matches the earlier strip prediction and which started with no compact-object warning. Matching area does not guarantee identical masks. The two strongest detections must pass the existing confidence check without a strong third detection. The broader projection uses shaft width learned from the difference between aligned short and long templates, with the existing margin. Only screw bags supplied this paired model.

## Results across 137 logical bags

Pairs show training seeds 42 and 7. Both projection controls use the new network to decide which cases to review.

| Method | Pooled logical Dice (%) | Mean logical Dice (%) | Mean combined Dice on 219 defective bags (%) |
|---|---:|---:|---:|
| Incoming | 95.642 / 95.384 | 80.393 / 79.268 | 79.826 / 79.090 |
| New labels, earlier narrow width | 95.650 / 95.392 | 80.651 / 79.453 | 79.987 / 79.206 |
| Broader width, fixed normal endpoints | 95.741 / 95.482 | 84.125 / 82.914 | 82.160 / 81.371 |
| Broader width, neural endpoints | 95.743 / 95.485 | 84.092 / 82.866 | 82.140 / 81.341 |

All 39 and 38 changed masks improved with neural endpoints. Most of the gain comes from the width correction. Fixed endpoints slightly outperform neural endpoints on the per-photo mean. The second run retains a poor prediction on logical bag 028 because it started with a compact-object warning. No healthy or structural predictions changed.

## Does the network recognize a repeated length?

For a separate diagnostic we sorted the two detected lengths on each healthy test photo. We formed simulated pairs by combining each shorter measurement with the shorter one from the preceding photo, wrapping at the start. We repeated this with longer measurements. These are edits of measured lengths, not images. We used the raw network without the review conditions.

| Measured pairs | Intact alarms | Short swaps flagged | Long swaps flagged |
|---|---:|---:|---:|
| All 122, seed 42 | 7 | 117 | 122 |
| All 122, seed 7 | 5 | 114 | 112 |
| Within normal tolerance, 113 at seed 42 | 0 | 113 | 113 |
| Within normal tolerance, 112 at seed 7 | 0 | 112 | 112 |

The filtered subset excludes difficult measurements using the same lengths that define the task. Its perfect scores cannot establish generalization. The unfiltered results show why we still rely on upstream checks. Benchmark failures influenced the design.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --exchange-extent
python -m unittest discover -s tests -p test_site_exchange_extent.py
```

For the diagnostic use `probe(net, lengths)` with the first two endpoints from `extent_dense.observe` on each sorted healthy test photo. Repeat after applying `reliable(lengths, span.limits)`.

We reused the upstream predictions and fitted span, refitted the aligned model and exchange network, and checked class order, truth areas and overlap bounds for all four methods across 1,568 photographs per seed. The other four products retained their upstream predictions. Both runs passed all 15 pooled targets.
