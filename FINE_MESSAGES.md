# Can the network learn how much to trust a boundary?

A [strict boundary rule](FINE_LINKS.md) removed many correctly highlighted pixels. We therefore kept the trained detector fixed and added a second network that can use a boundary score as a clue. It can revise a tile's score in either direction.

On each of three passes a tile receives four neighboring scores and their corresponding boundary probabilities. Opposite directions share the same boundary prediction. The image ends at its border, so the first column never receives information from the last. A small neural network with 12 hidden units uses this information, the original score and the current estimate to predict a correction to the original score. We reuse the same weights on every pass.

For the comparison without boundary probabilities, we replace just those inputs with zeros. Both refiners start from identical parameters, use the same 300 batches of healthy and artificially changed crops and learn from the same targets. The original boundary network remains frozen. Both refiners see its tile scores, so the comparison isolates the extra information in the explicit boundary outputs. Each method uses its own highest healthy validation response as the alarm cutoff. All use the original connected positive region rule for the final mask.

## Results on all five products

Each pair shows seeds 42 and 7. The raw comparison reproduced every saved validation cutoff, nonempty alert triple and aggregate score from the standard growth column of the boundary experiment. This is a separate development experiment. The integrated inspector remains unchanged.

| Measurement | Original scores | Neighbor scores | Neighbor scores and boundaries |
|---|---:|---:|---:|
| Mean structural Dice (%) | 7.92 / 5.88 | 7.99 / 6.22 | 7.98 / 6.20 |
| Pooled structural Dice (%) | 6.33 / 6.58 | 6.14 / 6.04 | 6.09 / 6.02 |
| Pooled logical Dice (%) | 19.49 / 5.00 | 18.90 / 4.31 | 18.97 / 4.30 |
| Pooled combined Dice (%) | 18.27 / 5.20 | 17.71 / 4.52 | 17.77 / 4.51 |
| Damage touched out of 432 | 52 / 45 | 53 / 46 | 52 / 46 |
| Healthy alarms out of 575 | 23 / 16 | 20 / 16 | 21 / 16 |

Adding explicit boundary inputs to the neighbor network improved 17 physical outlines in each run and worsened 21 / 28. It added no new physical overlaps and lost one in seed 42. Logical outlines improved on 48 / 35 photographs and worsened on 34 / 41. No method recovered damage on any image with an empty baseline prediction.

Both refiners improved mean structural Dice over the original scores slightly, and both reduced pooled structural Dice. The neighbor-only control achieved the higher mean in both runs. These results give no evidence that explicit boundary probabilities improved structural localization here. All refiners rely on the same initial scores. A useful next test would provide independent information about the normal appearance of the component at each location.

## Reproduction

The first command prints per-product results. The second compares the saved raw outputs against the original boundary study and checks that per-image changes explain the aggregate changes. The final audit reconstructs all saved scores from pixel counts and measures the effect of using the methods only when the existing inspector has no warning.

```bash
for seed in 42 7
do
    python -B -m fine_message_check "$seed" "${roots[@]}"
    python -B -m fine_message_audit "fine_links_${seed}.txt.xz" "fine_message_${seed}.txt.xz"
done
python -B -m fine_context_audit five_fresh_42.txt paired_fresh_7.txt fine_message_42.txt.xz fine_message_7.txt.xz
python -B -m unittest tests.test_fine_messages tests.test_fine_links tests.test_fine_context tests.test_fine_support
```
