# Finding a break around a compact part

After the [endpoint check](SITE_BARE_ENDS.md), bags 033 and 038 still had large warnings in the first run. The detector found the damaged parts but treated their unfamiliar appearance as evidence that the whole inventory was wrong. On 038 the part with the small break was actually the highest-ranked candidate in one run. Rejecting only uncertain candidates would miss it.

## Experiment

Sample 128 directions around each of the expected number of highest-ranked compact candidates. Across healthy training crops, take the median brightness at each radius. Retain the brighter band above the midpoint of the profile's range, provided it excludes the center and the outer boundary. For these runs the selected radii were 15 through 22 pixels.

For training, erase a random sector with noisy samples of the central brightness. A one-dimensional convolutional network predicts the erased directions. Circular padding keeps neighboring angles connected across the start of the array. Wider spacing in the later filters allows the network to compare the middle of a gap with both sides. A narrow network also responded to shadows.

Compare three criteria for replacing a broad warning. Each criterion has its own maximum measured on healthy validation candidates above the original presence cutoff.

1. The strongest neural gap prediction.
2. The strongest brightness drop relative to both sides, using the middle part of each radial sample.
3. The brightness drop multiplied by the neural probability. Both peaks must belong to the same part, though their angles can differ.

All three use the neural outline within the learned radial band at predicted probability above 0.2. The brightness comparison controls only the decision to replace the original warning. A candidate below the presence cutoff cannot trigger any replacement. The combination is the optional default for this experiment. The sector simulation, sampling, decision and outline rules were engineered with feedback from benchmark failures.

## Paired replay on all 341 bags

The incoming masks came from the endpoint experiment. Training used each seed's own candidates and healthy images. The comparison used the same fitted network for all three criteria within a run.

| Seed | Decision | Logical Dice | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Incoming | 88.882% | 6.889% | 20.344% | 85.423% |
| 42 | Neural | 87.909% | 8.680% | 21.174% | 85.238% |
| 42 | Brightness | 88.882% | 8.680% | 21.174% | 86.202% |
| 42 | Combined | 88.882% | 11.719% | 22.125% | 86.997% |
| 7 | Incoming | 90.220% | 8.355% | 20.026% | 87.415% |
| 7 | All three criteria separately | 90.220% | 11.657% | 20.825% | 88.287% |

The neural decision alone incorrectly narrowed a genuine logical warning on 123 at seed 42. The combined decision left all healthy and logical predictions intact in both runs. On 038 the revised warnings contained 77 and 84 pixels, with 61 of 102 annotated pixels covered in each. On 033 the first run covered 135 of 204 annotated pixels with 141 predicted. The second run already had a local warning on 033.

Neither run recovered a complete miss. There are still 47 and 46 complete structural misses, respectively. Only 017 still has a structural warning above 100,000 pixels in both runs. The search did not return a candidate centered on that broken part. This stage cannot correct that failure.

## Reproduction

```bash
python -m unittest tests.test_site_arc_gap tests.test_site_bare_ends tests.test_site_compact_core
python -m normal_parts.site_inventory_check "$BAGS" --partial --local --unseen --interior --bare-ends --arc-gap
```

For paired controls call `ArcGap.predict` on the same incoming masks with method 0, 1 or 2 in the order above. The default is 2.
