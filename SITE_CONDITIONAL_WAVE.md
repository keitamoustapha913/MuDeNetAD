# Finding dark texture beside shiny components

Two small, dark, threaded objects in bags 076 and 077 were invisible to the [incoming detector](SITE_ANCHORED_BAND.md). A simple measurement of local detail in dark patches overlapped the range observed on healthy packaging. We tested the existing [wave network](SITE_WAVE.md) in the shared inventory model. It learns where synthetic repeating patterns have been inserted into normal photos. It sees brightness, local detail and contrast-normalized detail.

The mobile component detector supplies the search region and scale from normal training images. The new review runs only on empty warnings. The earlier location and classification checks keep their decisions.

## Why one threshold failed

An unusually strong response on a bright validation patch set the second run's threshold to 4.904. The two dark defects scored 3.94 and 4.32. Both were missed. The strongest dark validation response was only 0.76. In the first run, relying on the dark maximum alone would have admitted several healthy patches because only three dark validation candidates were available.

We split proposals at the pooled median brightness inside the validation search region, 66 in both runs. Dark proposals must beat both the highest dark validation score and the 95th percentile of all positive validation scores with a segment. With no dark validation proposals the original maximum applies. The resulting limits were 2.243 and 3.806. Brighter proposals require a score above 1.5 times the original maximum. The percentile, factor and use of brightness were chosen during development.

## Replaying all 341 bags per seed

| Method | Structural Dice | Mean per damaged photo | Complete misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Incoming | 76.556 / 77.417% | 66.784 / 67.246% | 8 / 8 | 4 / 2 |
| Original maximum, all brightness levels | 76.753 / 77.417% | 68.682 / 67.246% | 6 / 8 | 6 / 2 |
| Original maximum, below pooled median | 77.285 / 77.417% | 68.682 / 67.246% | 6 / 8 | 4 / 2 |
| Conditional thresholds | 77.285 / 78.139% | 68.682 / 69.144% | 6 / 6 | 4 / 2 |

Only 076 and 077 changed in the final replay. The first run recovered 754 of 1,552 pixels and 1,117 of 1,197 pixels. The second recovered 699 and 1,158. All logical and healthy predictions stayed identical.

## Synthetic stress test

We inserted one patch using the training generator in a 96-pixel square on each of the 60 validation photos. Both runs used the same placement sequence from NumPy seed 2026 inside the bounding box of the first run's [healthy span support](SITE_SMOOTH_SPAN.md). The network ran in isolation. Numbers are photos with any overlap and mean Dice including misses.

| Rule | Detected | Mean Dice |
|---|---:|---:|
| Original maximum only | 54 / 47 | 79.20 / 70.50% |
| Original maximum and below median brightness | 17 / 16 | 25.95 / 24.26% |
| Conditional dark threshold only | 17 / 17 | 25.95 / 25.67% |
| Both conditional thresholds | 50 / 35 | 73.53 / 53.52% |

The bright branch improved synthetic sensitivity over the dark-only condition. It added no real detections. The unfiltered score recovered more simulated defects but produced two extra healthy alarms on real photos in seed 42. The synthetic backgrounds also calibrated the scores. These tests and the two benchmark cases do not establish blind generalization.

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags with `--wave-mode` omitted or set to `wave_open`, `wave_dim`, `wave_range` or `wave_conditional`. The range control allows brightness up to the largest validation photo median. It flagged one extra healthy photo in the first run.

## Verification

We repeated training in separate processes using the previously inferred search boxes and component radii. Network parameter and buffer bytes, thresholds and both newly recovered masks matched the replay at each seed. Both changed masks came from the dark branch. We then replayed the final two-branch implementation on all 341 bags per seed with upstream predictions held fixed. This is a module refit and paired comparison. Other products retain their preceding results.
