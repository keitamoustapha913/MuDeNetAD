# Teaching the detector where a bent tip belongs

A bent pushpin has a visible tip and a place where a straight tip should have been. The previous synthetic training masks also marked the space between them. The network learned to highlight too much background.

We aligned healthy components and simulated rotating or removing an end. The training mask covers its expected and observed paths. A convolutional decoder keeps track of position in the aligned crop. It learns from synthetic changes to normal images. The crop dimensions, bend simulation and decision rules are still engineered.

## Pushpin results

Each pair uses seeds 42 and 7. The middle comparisons reuse the existing detector and change the synthetic supervision. The last row also replaces the decoder.

| Experiment | Pooled structural Dice | Mean Dice per damaged photo |
|---|---:|---:|
| [Previous](SITE_UNASSIGNED.md) | 81.711 / 82.535% | 74.694 / 75.561% |
| Label only the two paths | 83.059 / 83.584% | 75.388 / 75.584% |
| Also rotate a finite segment | 83.251 / 83.575% | 75.484 / 75.352% |
| Also preserve spatial position | 83.829 / 84.491% | 76.785 / 77.811% |

The final model marked fewer correct pixels, but removed far more false positives. Both runs missed 3 of 81 damaged photos. Healthy alarms remained at 1 and 2 of 138. Logical predictions on defective photos were unchanged. The smaller warnings on healthy photos slightly improved pooled logical Dice.

Two fresh pushpin fits reproduced the final replay counts. Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on pushpins omitting `--site-completion`, with and without `--axis-paths`. The other four products retain their earlier counts. We inspected benchmark errors and explored cutoffs during development, retaining 0.5. This is a retrospective comparison.
