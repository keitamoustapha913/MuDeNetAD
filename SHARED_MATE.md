# Learning how far a missing part should extend

A shortened screw can look intact. On photo 089 the annotation covers the empty space where the screw should continue. A classifier that only highlights unusual material can miss every defective pixel.

## Finding and checking a partner

We integrated the earlier [length completion](normal_parts/length_completion.py) and [length recovery](normal_parts/length_recovery.py) experiments into the shared inspector. The same eligibility test ran on healthy images from all five collections. Only screw bags had the required recurring lengths at varying orientations. No product names or annotated endpoints were passed to the model.

- Every third training photo supplied contours at several brightness levels. Two recurring lengths emerged near 114 and 165 pixels. The estimated width was 23.66 pixels.
- A neural network learned which ends belong together from crops of healthy pieces. Another network practiced predicting missing counts when members of a healthy inventory were hidden.
- If the system found a shortened part, the remaining inventory determined how far to project its missing section. A separate duplicate-length check could fill empty predictions.
- Some apparent gaps contained metal. The new review rejects projections when the inventory is already complete with no predicted shortage or the projected median brightness reaches the fifth percentile of healthy part interiors. On this run the brightness cutoff was 110.95 on a 0–255 scale.

## What changed?

| Screw bag method | Mean logical Dice per defective image | Pooled structural Dice |
|---|---:|---:|
| Previous inspector | 62.26 / 61.94% | 85.455 / 85.176% |
| Allow unchecked projections | 73.37 / 73.56% | 83.353 / 84.953% |
| Only fill empty predictions | 68.56 / 70.86% | 85.455 / 85.176% |
| Always project to the shorter length | 69.25 / 69.87% | 85.455 / 85.176% |
| Always project to the longer length | 71.75 / 72.60% | 85.455 / 85.176% |
| Use inventory and check vacancy | **73.37 / 74.22%** | **85.455 / 85.176%** |

Pairs show seeds 42 and 7. Correct overlap on 089 increased from zero to 2,020 of 2,185 pixels, with 2,121 marked. Of 137 logical defects, 125 / 129 now have some correct overlap, up from 112 / 113. Pooled logical Dice reached 85.076% in both runs. Healthy and structural predictions were unchanged. The other four products keep their previous predictions.

## Is neural inventory prediction necessary here?

In 96 of 98 training sets containing two recognized parts, one was short and one was long. A control subtracted the observed counts from that most common inventory. With detections and eligibility held fixed, the resulting masks were pixel-identical to the neural projections in all 21 / 22 accepted cases. The experiment demonstrates the benefit of using the partner. It gives no evidence that a neural count predictor outperforms simple subtraction on this collection.

The detector still uses hand-designed contour selection, alignment and projection rules. We chose the vacancy check after reviewing benchmark failures. This remains a retrospective evaluation.

## Reproduction

The check refits the new stage on all five healthy collections, verifies eligibility and compares every candidate's area and overlap against the archives. The live runner checks the full stack separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
  python -B -m normal_parts.shared_mate_check "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_mate_live .artifacts/cross/screw_bag "$seed"
done
python -B -m normal_parts.shared_mate_control .artifacts/cross/screw_bag
python -B -m normal_parts.shared_mate_report
python -B -m unittest tests.test_shared_mate
```
