# Learning the width and ends of thin objects

The [shared edge classifier](SITE_THREAD.md#standalone-five-product-replay) missed part of the thin object in box 043. In box 023 a coarse texture warning already covered the object and prevented the classifier from checking it. That warning included 3,296 and 2,582 extra pixels across the two runs.

## Learning from healthy photographs

We generated 593 examples by inserting thin objects into every third healthy training photo from all five products. A first model trained on colored strips alone struggled with the reflective object. The revised simulation sometimes draws a dark strip with a bright center and varies the blur. We deliberately shift the estimated axis and endpoints. The network learns to locate the inserted pixels despite these starting errors.

One convolutional network per seed serves all five products. It reads a rotated patch of 25 by 129 samples with color, local contrast and coordinates. We project its probabilities back into the original image and keep pixels above 0.5. Line pairing, rotation, patch dimensions and the synthetic target geometry are still engineered.

If there is already a warning, we require it to be larger than the traced strip, no larger than the area of the sampled band, and to cover more than half of the trace. Otherwise we keep the warning. If the learned outline misses the trace altogether, we keep the trace.

## Real photographs

Each pair shows seeds 42 and 7. The trace comparison uses the same replacement rule as the neural outline.

| Box | Previous Dice (%) | Trace alone (%) | Neural outline (%) |
|---|---:|---:|---:|
| 023 | 36.80 / 42.87 | 83.51 / 83.51 | 86.45 / 88.22 |
| 043 | 83.82 / 83.82 | 83.82 / 83.82 | 87.22 / 84.25 |

On 023 the replacement rule accounted for most of the gain. The neural outline covered 839 and 921 of 1,032 annotated pixels, losing 137 and 65 correct pixels versus the earlier texture warning while reducing extra pixels to 70 and 135. On 043 coverage rose from 342 to 396 and 369 of 456 annotated pixels. The number of complete misses stayed unchanged.

We regenerated line proposals on all 1,568 photos per seed and checked their counts against the earlier archive. We reused prior counts where the area check ruled out replacement. We reconstructed the earlier texture mask on 023 and verified its total and overlap before comparing outlines. Refitting from the integrated sampling code reproduced the training crops and both networks' weights. Only the two boxes changed. These are retrospective results. Real failures informed simulation choices and we compared several probability thresholds.

## Simulated strips on healthy validation images

We inserted a strip in each of 305 healthy validation photos using the earlier insertion function and sampling seed 17. These photos also contributed to the edge classifier's calibration. We measured the outlines only when the classifier raised a warning. A warning with zero overlap would still count.

| Training seed | Warnings | Mean trace Dice (%) | Mean neural Dice (%) | Improved outlines |
|---|---:|---:|---:|---:|
| 42 | 24/305 | 73.81 | 86.88 | 22/24 |
| 7 | 43/305 | 75.16 | 87.98 | 39/43 |

Few simulated objects triggered a warning. The conditional scores measure outline quality and cannot establish reliable detection. In each run just one connector simulation triggered a warning.

## Reproduction

Compare `thread_paired`, `strand_trace` and `strand_neural`. Use the order below to reproduce the sampled crops.

```sh
python -m unittest tests.test_site_strand tests.test_site_thread
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --strand
```

With the fitted models in the runner, compute the conditional validation results as follows.

```python
for seed in (42, 7):
    rng = np.random.default_rng(17)
    rows = np.vstack([
        site_strand.validation_dice(
            line_models[seed][root], strip_nets[seed],
            load_normals(root / "validation/good"), rng
        )
        for root in roots
    ])
    print(seed, len(rows), rows.mean(0), (rows[:, 1] > rows[:, 0]).sum())
```
