# Learning when a straight edge is unusual

A tray rim and a thin foreign object can both look like smooth lines. Our [first line detector](SITE_FILAMENT.md) kept only the roughest quarter of surroundings and the least frequent tenth of locations. It also skipped entire product layouts after a false alarm on a healthy pushpin tray. Those choices made the detector harder to transfer.

## One classifier for five products

We draw a narrow strip at a random angle and location on every second healthy training photo. We vary its color, transparency, length, width and central reflection. The known position of the insertion tells us which detected edges follow it. Training uses 376,031 original segments and 3,061 simulated positive segments. Simulations stay fixed while network initialization and batch sampling vary between seeds 42 and 7.

A shared neural network learns how length, nearby parallel edges, smoothness, contrast, surrounding texture and frequency at that location interact. Every product uses the same weights. Each learns its own edge frequency map and alarm threshold from healthy photos. The threshold is the highest individual score on training and validation examples, with a floor at zero. There is no product name, route check or percentile filter for texture or frequency in this stage.

A strong isolated edge caused false alarms. We now average each positive score with its strongest positive aligned neighbor and require the pair to clear that same threshold. We fit a common direction to connected supporting segments. The central 80% of sideways positions determines width with a one-pixel allowance on each side. The outline extends one estimated width past each end. These geometric choices and the simulation remain engineered.

This stage **replaces** the previous line check. It fills empty masks after the [reflection stage](SITE_GLAZE.md). It never replaces existing logical or physical predictions.

## What the controls showed

Each pair lists seeds 42 and 7. Additional alarms and recoveries are relative to the reflection stage.

| Classifier experiment | Physical photos recovered | Additional healthy alarms |
|---|---:|---:|
| Single edge sufficient | 2 / 3 | 2 / 4 |
| Paired edges without texture and frequency inputs | 0 / 0 | 0 / 0 |
| Paired edges with classifier trained on the other four products | 2 / 2 | 0 / 0 |
| Paired edges with shared weights trained on all five | 2 / 2 | 0 / 0 |

One isolated edge on damaged connector 006 reached 278 of 372 marked pixels in the second run, but predicted 1,384 pixels. The paired version missed this case. Inspection of wire surfaces deserves separate attention.

The same two breakfast boxes accounted for both recoveries even when all box examples were omitted from classifier fitting. The transfer control still uses normal target photos for the frequency map and threshold. It tests transfer of the classifier only. It also shares earlier stages with the other runs. This is a retrospective comparison on familiar products.

## How closely did the new outlines match?

| Box | Earlier Dice | New Dice | Marked pixels | New overlap | New prediction |
|---|---:|---:|---:|---:|---:|
| 023 | 80.97% | 83.51% | 1,032 | 970 | 1,291 |
| 043 | 71.76% | 83.82% | 456 | 342 | 360 |

The outline on 023 lost 32 correct pixels while removing 120 incorrect pixels. On 043 it recovered 79 more correct pixels. Mean structural Dice per damaged box rose from 48.31% / 51.76% to 48.47% / 51.92%. Complete misses remained unchanged. The earlier fixed scoring control also found both objects. The new evidence supports sharing the classifier and removing manual eligibility rules. The improved Dice comes from the outline change.

## Reproduction

Use this order so the training examples and batches match. The first command fits the shared model, the reduced-input control and five transfer fits per seed. It compares all nonempty proposal counts before merging with prior results. The second runs the five-product replay and checks the original annotation areas. Matching counts do not prove pixel identity. A fresh end-to-end rerun and blind evaluation remain open.

```sh
python -m normal_parts.site_thread_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_thread_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```

## Standalone five-product replay

We integrated the shared classifier into the standalone pipeline after [edge reconstruction](SITE_RECESS.md). The earlier results above used a different upstream detector. In this replay box 023 already had a prediction, so the line check left it untouched. Box 043 was still empty. A narrow, straight object crossed a compartment with a highly variable texture.

We refit both shared classifiers from healthy training photos and synthetic insertions. The five collections share one set of network weights for each method and seed. Each collection supplies its own healthy edge frequency map and threshold. The standalone runner reuses the loaded training and validation arrays. Existing predictions bypass the check. The method does not read ground truth or archived counts at prediction time.

| Method | Additional real defects found, seeds 42 / 7 | Additional healthy alarms |
|---|---:|---:|
| Paired edges without surrounding texture and frequency | 0 / 0 | 0 / 0 |
| Full classifier, single edge | 1 / 1 | 2 / 4 |
| Full classifier, paired edges | 1 / 1 | 0 / 0 |

We scored 597 and 604 empty predictions and compared the three methods' pixel counts with the earlier proposal archive. All eligible counts matched. The remaining records came from the preceding replay. The paired classifier changed only box 043, where 342 of 360 predicted pixels overlapped the 456 annotated pixels. Dice was 83.82%. It missed 114 annotated pixels. No logical prediction changed.

Mean structural Dice per damaged box rose from 54.25% and 51.96% to 55.18% and 52.89%. Complete structural misses across all five collections fell from 35 and 38 to 34 and 37 of 432. All 15 pooled thresholds still passed in both replays.

For a transfer control, we trained the classifier on the other four products and rescored all eligible breakfast boxes. Both runs again changed only 043 and produced the same counts. This tests transfer of the classifier on one real example. Healthy box images still supplied the frequency map and calibration threshold. This result was already known from the earlier experiment, and the geometric pairing and outline rules are still engineered.

To refit the complete standalone pipeline, compare `recess_selected`, `thread_no_context`, `thread_single` and `thread_paired`. Supply the roots in the order shown to reproduce the training batches.

```sh
python -m unittest tests.test_site_thread
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --thread
```
