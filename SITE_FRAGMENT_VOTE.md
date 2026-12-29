# Finding a damaged part outside the original candidate list

After the [local crop check](SITE_CANDIDATE_DAMAGE.md), damaged bag 017 still triggered a warning across most of the enclosure. The closest original detection was 41 pixels from the center of the annotated damage, beyond the half-width of its crop. A missing attachment on an elongated part and a large component with an unusually wide opening also caused inventory warnings. A larger crop around the same point would still assume the original search had found the right object.

## Three searches on healthy-image evidence

1. **Broken components.** We compared a filter learned by averaging edge directions around healthy detections with the existing method that projects gradients toward possible centers at two learned radii. Both searches exclude already detected parts. We multiply each peak by the angular network's probability of a gap and require a score above healthy validation. The learned filter found the fragment center on 017 but did not exceed the validation threshold. The two-radius vote recovered it in both runs. The selected path uses the latter.
2. **Attachments and openings.** Before accepting a broad inventory alarm, we reuse the [interior reconstruction](SITE_COMPACT_CORE.md) and [endpoint networks](SITE_BARE_ENDS.md). A false endpoint warning on logical bag 089 came from the seam outside the estimated enclosure. We now require the midpoint of the proposed shaft to be inside it. The endpoint outline still marks both ends because the absent attachment's direction can be ambiguous.
3. **Unusual sizes.** The [scale classifier](SITE_RING_SCALE.md) was trained on stretched profiles from healthy parts. Its original search retained seven ranked centers here. We instead consider local maxima of distance to an edge throughout the learned enclosure, between one and 3.5 times the estimated detection radius. A consistent brightness rise must support the opening. The network score and the measured inner radius must both exceed their healthy validation maxima at the same center. We evaluate each criterion alone as a control.

For the remaining broad warnings we measure the sum of the predicted gap probabilities around the part, multiplied by the strongest local contrast drop. This allows a wider, moderately confident break to count. The candidate must be above the presence threshold but weaker than the median last expected detection in healthy training. Without the confidence check a logical replacement on bag 123 could be mistaken for damage. This final comparison was motivated by a missed break on 033 in the second run.

## Results on 341 bags

Pairs give seeds 42 and 7. The two edge methods are alternatives. The attachment and interior checks follow the two-radius vote. The four size comparisons share the same incoming masks.

| Method | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Previous local damage model | 80.299 / 85.074% | 7.700 / 4.888% | 77.932 / 79.562% |
| Learned edge filter | 80.299 / 85.074% | 7.700 / 4.888% | 77.932 / 79.562% |
| Two-radius voting | 80.299 / 85.074% | 10.314 / 5.531% | 78.643 / 80.305% |
| Also check attachments and interiors | 80.299 / 85.074% | 15.980 / 9.820% | 79.357 / 82.605% |
| Ranked centers and scale network | 80.299 / 85.074% | 24.481 / 13.959% | 79.388 / 82.629% |
| Wider search, network only | 80.224 / 85.003% | 41.621 / 27.316% | 79.540 / 83.480% |
| Wider search, measured radius only | 78.345 / 83.189% | 43.433 / 28.007% | 77.755 / 81.752% |
| Wider search, both criteria | 80.299 / 85.074% | 43.585 / 27.952% | 79.686 / 83.617% |
| Also integrate weaker gaps | 80.299 / 85.074% | 43.585 / 44.075% | 79.686 / 84.441% |

The criteria agree on six large-part cases. The network alone also replaced a correct local warning on a stained part and changed logical case 046. Using radius alone reduced the first run's logical Dice below 80%. Development used test failure inspection, including the comparison of thresholds and replacement policies. These results need independent confirmation.

## How much did individual bags improve?

The final model eliminated all warnings covering more than 50,000 pixels on damaged bags, down from two and six. It improved eight and eleven damaged photos respectively. Five additional photos had some overlap in each run, leaving 48 and 43 complete misses out of 82. Mean structural Dice per photo rose from 19.20 / 20.14% to 26.80 / 30.04%. Healthy and logical pixel counts were unchanged.

Six large-part cases contributed 35,352 of the 51,208 / 52,875 correctly highlighted pixels. Excluding them reduces pooled structural Dice to 20.05 / 21.49%. Most damaged bags still need better localization.

## Five-product experimental replay

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 86.758 / 86.894% | 85.838 / 86.092% | 86.653 / 86.816% |
| Breakfast box | 86.106 / 82.405% | 44.358 / 38.729% | 74.743 / 70.639% |
| Screw bag | 80.299 / 85.074% | 43.585 / 44.075% | 79.686 / 84.441% |
| Pushpins | 91.820 / 91.820% | 28.376 / 23.256% | 91.057 / 90.378% |
| Splicing connectors | 95.386 / 95.327% | 19.936 / 20.345% | 90.958 / 91.010% |
| **All five** | **87.001 / 87.616%** | **49.280 / 45.241%** | **82.802 / 82.961%** |

Mean structural Dice per damaged photo reached 26.749 / 27.510%. The detector completely missed 242 / 233 of 432 damaged products and 26 of 561 logical cases. It flagged 14 / 19 of 575 healthy products. Breakfast boxes accounted for over a million incorrectly marked pixels in each structural evaluation.

We repeated the new edge, interior, endpoint and scale fits on healthy images with cached detections. All eight comparisons reproduced the per-photo counts at both seeds. We reused the earlier span and angular models and the other four products' records. We checked the classes and annotation areas across all 1,568 photos per seed and independently aggregated the counts. The stronger hybrid benchmark is unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_edit_check "${roots[2]}" --damage
python -m normal_parts.site_set_route "${roots[@]}" --damage
python -m unittest discover -s tests -p 'test_site_fragment_vote.py'
```
