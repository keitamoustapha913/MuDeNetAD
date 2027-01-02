# Finding thin marks on curved wires

After the [housing study](SHARED_HOUSING.md), five misses in both runs were small changes in the wire surface. The source photos are already 640 pixels wide, the working resolution. A mark can change color while leaving the wire width and direction nearly unchanged. The earlier central strip also covered only 74 of 193 annotated pixels on photo 039 and 69 of 247 on 040.

## Following the whole gap

The attachment model locates the two supports and estimates the typical thickness of the colored link between them. The inspector follows the middle of the colored material in each column, smooths brief interruptions and samples a straight strip along the curve. The new strips covered all annotated pixels on 039 and 040. That coverage describes the area inspected, not the predicted defect.

Each strip row is compared with its own median color. The inspector separates changes in brightness, color strength and hue. Clustering the center colors of 96 healthy training strips yielded three groups of 28, 31 and 37. The system estimates the normal range of each measurement separately for each row and color group using healthy training and validation photos.

The network trained on six simulated marks per training strip, 576 edits in total. A small convolutional network receives three signed deviations, their absolute values and the position across the strip. To avoid false alarms near the supports and the wire edges, only a peak inside the central area can start a warning. The peak must exceed all healthy calibration responses. The outline can then extend beyond that area. The inspector places each warning back on the original curve.

## What worked on 312 connector photos?

Each pair shows seeds 42 and 7. A hit means at least one pixel overlaps the annotation. Mean Dice gives every damaged photo the same weight.

| Method | Hits out of 85 | Healthy alarms out of 119 | Pooled structural Dice (%) | Mean per damaged photo (%) |
|---|---:|---:|---:|---:|
| Previous inspector | 76 / 75 | 0 / 0 | 87.342 / 87.394 | 67.098 / 65.880 |
| Statistical check across all colors | 79 / 79 | 0 / 0 | 87.394 / 87.504 | 69.515 / 69.157 |
| Statistical check by color group | 81 / 81 | 3 / 3 | 87.310 / 87.418 | 70.948 / 70.577 |
| Network with simulated cutoff | 81 / 80 | 0 / 0 | 87.425 / 87.471 | 71.235 / 69.353 |
| Network with zero cutoff | 81 / 80 | 0 / 0 | 87.407 / 87.481 | 71.310 / 70.278 |
| Network with all-color fallback | **81 / 81** | **0 / 0** | **87.407 / 87.537** | **71.310 / 71.138** |

On 180 simulated validation edits per run, both networks chose an outline cutoff of 2 among six integer values from −2 through 3. On real marks this often produced short outlines. We retained the zero cutoff because it gave better mean overlap in both runs, although pooled overlap was slightly lower in seed 42. A separate statistical check across all colors runs as a fallback when the network is silent. It recovered a break on 035 in the second run. The first run already detected that defect before this study.

| Newly found photo | Actual pixels | Predicted pixels | Correct pixels | Dice (%) |
|---|---:|---:|---:|---:|
| 001 | 45 | 35 / 18 | 27 / 17 | 67.50 / 53.97 |
| 004 | 53 | 72 / 53 | 48 / 46 | 76.80 / 86.79 |
| 011 | 125 | 209 / 135 | 120 / 105 | 71.86 / 80.77 |
| 035, seed 7 only | 457 | 301 | 277 | 73.09 |
| 039 | 193 | 139 / 126 | 117 / 119 | 70.48 / 74.61 |
| 040 | 247 | 442 / 381 | 246 / 244 | 71.41 / 77.71 |

Only previously empty predictions changed. Logical predictions and healthy alarms were unchanged. Both runs still missed 019, 021, 047 and 048. The first two involve housing damage and the others involve foreign objects outside the wire. The method assumes a traceable colored link. The sampling geometry, peak restriction and fallback are engineered. Real benchmark failures guided the choices of cutoff and fallback. An independent blind evaluation is still needed.

## Verification and reproduction

A second fit using saved strips and a separate connected-component implementation reproduced the connector metrics. Recounting the final image masks gave 223,257 / 223,288 correctly marked pixels among 251,081 / 250,389 predicted pixels against 259,765 annotated structural pixels.

Run from the repository root with the five collections extracted.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_strand_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_strand_${seed}.txt" -
done
```

The command refits the earlier inspector on eligible products. Recorded runs used verified housing masks and refitted the attachment and wire models. The four other products retained archived scores after healthy eligibility checks. See [seed 42](shared_strand_42.txt) and [seed 7](shared_strand_7.txt) in the [connector report format](SHARED_CONTACT_PATH.md).
