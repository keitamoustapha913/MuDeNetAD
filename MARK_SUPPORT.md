# Checking whether a surface mark fits on the learned material

The [voting experiment](MARK_CONTEXT_STABILITY.md) had a systematic error on breakfast structural photo 077. All five members at both benchmark seeds marked a dark point close to a fruit edge. The annotation was in another compartment. The area available for a local outline crossed the learned material boundary by six pixels out of 317. The detector previously clipped its output after scoring the point, leaving 209 incorrect pixels.

## Change and controls

Before drawing a context warning, require that its potential output disk fits inside the learned material and the photograph. The radius is still half the short dimension of the sampled patch. This is a geometric guard on the scope of the color comparison. The region is learned from healthy photographs. The guard is engineered and motivated by a test failure.

The network can still observe the wider surroundings. Removing exterior pixels from its input after training changed its input distribution and produced 836 healthy photo alarms across 24 individual models. Restricting training and calibration to interior candidates also reduced recovery of puncture 061 from nine to eight of the original 11 fits. We retained all healthy training and calibration examples.

## Effect across the 90 structural photographs

We reused the 24 individual fits from the [seed study](MARK_CONTEXT_STABILITY.md). The last two rows count photo and model pairs. A photograph can contain both a correct and a misplaced point. Center placement alone cannot measure mask overlap.

| Measure | Before | With coverage check |
|---|---:|---:|
| Proposed points inside an annotation before neural selection | 161 | 149 |
| Photos with at least one such point | 46 | 46 |
| Photo and model pairs with a correct warning center | 49 | 49 |
| Photo and model pairs with a misplaced warning center | 27 | 4 |

The change removed the 23 individual warnings on 077. Three healthy photo alarms across the 24 single models remained. The two five-member benchmark groups still raised no healthy alarms. The [updated isolated proposals](normal_parts_mark_support_results.json) differ from the [earlier counts](normal_parts_mark_context_vote_results.json) only on 077. The earlier inspection stages already supplied a mask on this photo. Final Dice is unchanged. Future defects close to a material edge could lose their only candidate.

## Reproduction

Use the environment in [the five-product setup](LIVE_INVENTORY.md). The first command compares the 24 individual fits. The other two compare the masks after voting.

```bash
python -m normal_parts.mark_context_stability "${roots[1]}" --support
for seed in 42 7
do
    python -m normal_parts.mark_context_check "$seed" "${roots[1]}" --allow-partial
    python -m normal_parts.mark_context_check "$seed" "${roots[1]}"
done
```
