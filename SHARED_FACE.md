# Learning whether a component changed and whether a link is visible

After the [material review](SHARED_TRANSFER.md), splicing connectors had the most defective pixels in completely missed damage cases, 148,857 / 211,936 across the two runs. Twelve photos had changes across an entire end piece. Six nearly colorless connections were mistaken for missing links or relationship errors. Those warnings included large areas of healthy background or both end pieces.

## Two appearance checks

The [part review](normal_parts/shared_face.py) uses the two regions detected by the [span model](SHARED_SPAN.md). It aligns their rotations, mirrors the second region so both face the same direction and resizes each to 24 by 24 pixels. We compare each crop with its nearest healthy example. A convolutional network also learns to outline simulated changes in contrast, color and orientation on part or all of a healthy crop.

For clear or conflicting inventories we check whether the mean squared difference from the closest example exceeds its largest healthy validation value. If the median pixel difference exceeds 45% of that crop's mean squared difference, we use the full component rectangle. Otherwise we keep locations over a quarter of the maximum smoothed squared difference. When the mean difference is within range, two other measurements can trigger a local warning. Both the average neural response and the peak neural response multiplied by the smoothed squared difference must exceed their respective healthy limits.

The [grayscale network](normal_parts/shared_bridge.py) learns from healthy connection masks inferred using color. It predicts whether the center of an 11 by 21 grayscale window belongs to a connection. During training we randomly change brightness and reduce contrast on the connection. In a missing-link or conflict warning, a connected prediction spanning over 75% of the gap with fewer than 10% high-chroma pixels replaces the broad warning. This kept all 12 actual missing-link warnings intact and tightened six damage outlines in both runs.

## Connector results

Each pair shows seeds 42 / 7. A hit requires one correct pixel on a damaged photo. The table counts false positives on healthy photos in pooled Dice.

| Method | Structural Dice % | Mean structural Dice % | Hits out of 85 |
|---|---:|---:|---:|
| Previous | 18.27 / 15.01 | 7.74 / 5.81 | 18 / 14 |
| Neural part alarm with full rectangle | 51.29 / 18.44 | 25.60 / 9.67 | 44 / 26 |
| Nearest healthy example with full rectangle | 58.38 / 57.86 | 23.57 / 22.30 | 33 / 32 |
| Combined part review | 61.96 / 60.90 | 33.28 / 28.81 | 44 / 38 |
| Also check grayscale path without augmentation | 72.80 / 73.33 | 36.16 / 32.35 | 44 / 38 |
| Also vary path brightness and contrast | **78.83 / 77.77** | **37.72 / 33.23** | **44 / 38** |

The closest-example comparison accounts for much of the gain. The neural part alarm alone was unstable. Grayscale augmentation improved the outlines on already detected cases. Thresholds and policy choices were informed by this benchmark. Both runs use the same test photographs.

The selected combination left all 119 healthy connectors clear. All 108 logical cases retained their original predicted area and overlap. Connector logical Dice remained 86.63 / 86.66% and combined Dice reached 86.20 / 86.18%. Many smaller defects remain undetected. The four other product routes reuse the previous counts. Across all five products the optional inspector reaches pooled logical, structural and combined Dice of 85.42 / 85.47%, 74.06 / 73.75% and 84.38 / 84.37%. Eleven of fifteen targets pass.

## Reproduction

Run in the vision environment. Only connectors qualified for the span route in the five-product evaluation. The archive commands measure the two checks independently and verify the preceding span counts. The live comparison refits the full route and checks annotation, prediction and intersection areas per photo.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/splicing_connectors
for seed in 42 7; do
    python -B -m normal_parts.shared_face_check "$seed" "$root" | gzip -9n | base64 > "shared_face_$seed.txt"
    python -B -m normal_parts.shared_bridge_check "$seed" "$root" | gzip -9n | base64 > "shared_bridge_$seed.txt"
    python -B -m normal_parts.shared_face_live "$root" "$seed"
done
python -B -m normal_parts.shared_face_report
python -B -m unittest tests.test_shared_face
```

For inference, use FaceReview.learn(train, valid, seed) with the healthy BGR arrays in the [live example](SHARED_LIVE.md). Its predict method takes one image. The default Inspector remains unchanged.
