# Which edge of a connector is different?

On logical photo 018 a wire enters the bottom position on both ends. One support has three positions, the other has two. The [earlier check](SITE_SOCKET.md) marked the wire and both edges of each support. The lower edges agree. Highlighting them needlessly reduced Dice to 46.68%.

## Predicting one end from the other

The [normal connection model](BRIDGE.md) discovers recurring support sizes and corresponding attachment positions. On 351 of 360 healthy training photos it could measure both attachments. We used one end as input and the automatically discovered class on the opposite end as the training label, then reversed their roles. The network receives the distances from the attachment to both edges, measured in units of the typical spacing between positions. A hidden layer of 32 units predicts one of ten observed attachment classes.

For an existing size warning we require the support bodies to agree with the colored regions and the two size groups to differ. We align observed and predicted outlines at the learned attachment position and compare their upper and lower boundaries separately. If the difference exceeds half the normal spacing, we mark the region between the boundaries, allowing half a wire width of extra thickness in total. The observed wire stays in the prediction. The representation, eligibility checks and drawing rules are hand-designed.

On healthy validation photos we could measure 58 of 60 pairs. Both training starts predicted all 116 opposite-end labels correctly. These are automatically assigned labels. A comparison that retrieves the closest healthy example in the same two-dimensional input space also achieved 116 out of 116.

## Results on different-sized supports

| Logical photo | Previous Dice | New Dice | Marked pixels | Predicted pixels | Overlap |
|---|---:|---:|---:|---:|---:|
| 012 | 63.57% | 84.27% | 18,398 | 17,606 | 15,170 |
| 013 | 72.28% | 91.12% | 25,842 | 25,992 | 23,615 |
| 015 | 67.95% | 95.16% | 17,149 | 16,914 | 16,208 |
| 016 | 69.08% | 89.78% | 24,709 | 24,865 | 22,255 |
| 017 | 71.85% | 91.26% | 24,280 | 24,071 | 22,062 |
| 018 | 46.68% | 86.26% | 11,109 | 11,208 | 9,625 |
| 019 | 61.08% | 84.04% | 10,738 | 11,017 | 9,141 |
| 020 | 67.99% | 85.86% | 25,116 | 25,140 | 21,576 |

Both seeds and both methods produced the same counts for each of the eight photos. The comparison supports using opposite-end information to choose the boundary. It gives no evidence that the neural predictor outperforms retrieval. Five of the narrower predictions lost some correct pixels while removing much larger areas of false positives.

Connector logical Dice rose from 93.83% / 93.82% to 94.86% / 94.85%. Mean logical Dice per connector rose from 84.35% / 84.29% to 86.08% / 86.03%. No other photos changed.

## Verification

The first command refits both models at both training starts on all five collections. The second merges those counts with the [width review](SITE_DOUBLE.md) and checks annotation sizes and sensitivity. Earlier predictions come from saved counts. We inspected benchmark errors during development, so independent evaluation remains necessary.

```sh
python -m normal_parts.site_flank_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_flank_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
