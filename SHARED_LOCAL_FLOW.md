# Learning how normal patch appearance varies by location

After the [material exchange review](SHARED_BLEND.md), 260 of 432 damaged products had zero correct pixels in each run. At seed 42 the inspector returned empty masks on 72 of 82 damaged bags and 75 of 85 damaged connectors. In three other bag cases it marked over 137,000 pixels for defects smaller than 1,000 pixels. These failures call for separate tests of recovering missed damage and narrowing existing warnings.

## What the network learns

The optional [FlowReview](normal_parts/shared_local_flow.py) fits the same algorithm separately on healthy photos from each collection. Each location has a description of its normal colors, brightness and texture at two scales. The network learns the distribution of 18 patch measurements given their local means and log-transformed standard deviations. This gives it a way to learn that the same texture is ordinary in one place and unusual elsewhere. It receives no product names, component coordinates or real defect annotations.

We use every third training photo and fit a conditional normalizing flow for 900 steps. Every fourth example in that subset estimates the median and spread of the network response per location. Healthy validation photos set separate maxima for the smoothed raw score, smoothed standardized score and unsmoothed standardized score.

## Which warnings help?

Numbers show seeds 42 / 7. A hit means at least one correct pixel. All comparisons use the same 1,568 photographs per seed. The new network ran on every photo. We combined its counts with previously recorded predictions by selecting one entire mask per photo.

| Policy | Pooled logical Dice % | Pooled structural Dice % | Mean structural Dice % | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Previous inspector | 85.42 / 85.21 | 55.64 / 54.90 | 23.78 / 24.00 | 172 / 172 | 7 / 9 |
| Allow smaller raw outlines to replace warnings, half peak | 67.12 / 71.87 | 56.03 / 53.83 | 24.45 / 23.65 | 208 / 204 | 36 / 32 |
| Fill empty predictions only, raw score at 20% of peak | 85.36 / 85.17 | 55.92 / 55.23 | 28.80 / 29.21 | 219 / 219 | 36 / 32 |
| Fill empty predictions with additional support, half peak | 85.42 / 85.21 | 56.09 / 55.21 | 27.88 / 26.96 | 209 / 204 | 11 / 16 |

The selected review requires both the smoothed raw and unsmoothed standardized scores to trigger on the photo. The peaks can be at different locations. The connected region above 20% of the raw peak must cover at least 1,000 pixels at a 640-pixel long edge. We return the peak component above 50%. The minimum area reduces false alarms but risks rejecting tiny defects. We chose these settings after inspecting benchmark results. The two seeds measure repeatability on a familiar benchmark.

| Product | Structural Dice % | Mean structural Dice % | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottles | 85.75 / 86.09 | 72.53 / 73.12 | 93 / 94 | 5 / 7 |
| Breakfast boxes | 64.14 / 62.57 | 29.36 / 29.32 | 48 / 48 | 3 / 6 |
| Screw bags | 3.70 / 6.72 | 8.72 / 7.02 | 19 / 15 | 3 / 3 |
| Pushpins | 16.76 / 14.59 | 14.96 / 13.13 | 31 / 33 | 0 / 0 |
| Splicing connectors | 18.27 / 15.01 | 7.74 / 5.81 | 18 / 14 | 0 / 0 |

Mean combined Dice rose from 49.85 / 49.78% to 51.77 / 51.15%. Pooled combined Dice reached 82.07 / 81.63%. Ten of fifteen product targets still pass. Three oversized bag predictions remain untouched. The next question is how to distinguish damage to a present object from evidence that the object is missing.

## Reproduction

Run in the vision environment with the five product directories as positional arguments. Use FlowReview.learn(train, valid, seed) with the same arrays as the [live inspector](SHARED_LIVE.md) for new images. The default inspector remains unchanged.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -B -m normal_parts.shared_local_flow_check "$seed" "$@" | gzip -9n | base64 > "shared_local_flow_$seed.txt"
done
python -B -m normal_parts.shared_local_flow_report
python -B -m unittest tests.test_shared_local_flow
```

Report codes start with 0 for smoothed raw, 1 for smoothed standardized and 2 for unsmoothed standardized. The second digit gives the outline threshold in tenths of the peak. True enables replacement of larger existing warnings.
