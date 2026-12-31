# Training the missing-part scorer independently of directory order

Each collection learns its own reference layout. The single-missing-part scorer learns from the other collections. Previously it took 64 examples from one collection at a time in the order supplied to the program. Reversing the paths changed which examples received each random draw and the sequence of optimizer updates. Fixing the random seed could not prevent that.

The new transfer method orders the source batches by shape, data type and content of the exact tensors used for training. This keeps the same model, 600 updates and sampling budget. It uses no collection names, annotations or target examples. Two sources identical on all these inputs can trade places without affecting the update. The caller still receives models in the original order. This change only addresses the order of collections, not the order of photographs within them.

## Checking the effect

For each target product we fit the old and new scorers twice with the four other sources in forward and reverse order. We test three types of inputs.

1. Delete each detected landmark in turn from each healthy test layout.
2. Hide the last landmark in each healthy validation layout, as used in the vacancy threshold calculation.
3. On test images with one fewer visible landmark than expected, predict a center one image at a time.

A change means any difference in either coordinate, including floating point rounding. The last group includes hypothetical candidates before eligibility checks. The live detector skips the single-vacancy branch on screw bags. The breakfast boxes use a separate decoder after validation.

## Results

The [measurements](normal_parts_source_order_results.json) use saved landmark detections. The original position errors matched the previously recorded fresh [decoder study](normal_parts_layout_decoder_results.json) on all ten product and seed pairs to within one millionth of a pixel.
Fresh refits from photographs reproduced the complete source-order report exactly at seeds 42 and 7.

| Input | Seed 42 changes before | Seed 7 changes before | Changes after, both seeds |
|---|---:|---:|---:|
| Hidden healthy test landmarks | 249 / 3,046 | 500 / 3,046 | 0 / 6,092 |
| Validation centers | 60 / 305 | 65 / 305 | 0 / 610 |
| Single-vacancy test candidates | 34 / 99 | 36 / 121 | 0 / 220 |

At seed 7, installing the new schedule changed five pushpin test centers relative to the old forward order. We refit the pushpin vacancy model on healthy photographs using the saved detections. All 38 candidate masks matched pixel for pixel and both thresholds were 0.7131755948. The pushpin healthy deletion error decreased from 49.106 to 49.037 pixels. The unused screw-bag scorer worsened from 73.812 to 73.995 pixels. The improvement demonstrated here is repeatability. This experiment provides no evidence of a Dice gain or generalization to an unseen collection.

A separate test checks identical learned parameters across all 24 permutations of four synthetic sources, including two with identical features and different targets.

## Reproduction

Use the five roots from [the inspection setup](LIVE_INVENTORY.md). The check refits landmark detectors from the original photos. Each count array follows the three groups above. The RMSE array reports healthy deletion error in pixels for the original, reversed and new training schedules.

```bash
for seed in 42 7
do
    python -m normal_parts.source_order_check "$seed" "${roots[@]}"
done
python -m unittest tests.test_source_order
```
