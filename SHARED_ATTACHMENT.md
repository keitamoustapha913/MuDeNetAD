# Learning where to compare two attachments

Imagine a wire plugged into the upper opening on one side and the lower opening on the other. Both ends can look normal individually. To find the mismatch, we need to see where the wire meets each end.

In the first run the [previous inspector](SHARED_AMOUNT.md) missed every annotated pixel on 21 of 108 logical connector photos. Thirteen of these photographs showed a connection between different positions. A single color cutoff sometimes discarded faint blue wires. Measuring farther along a bending wire also made the endpoints harder to compare.

## Learning from 360 healthy training photos

The same code looks for two consistently separated regions in each collection. It estimates their orientation and width, then samples six overlapping strips outward from the inward facing edges. For each strip it finds a peak in color strength and averages nearby positions with stronger pixels receiving more weight. A faint wire can supply a position even when it falls below a global color cutoff.

PositionNet hides one end and predicts its position from the other. It ranks strips by how reliably each end predicts the other. Both seeds selected the nearest strip. The largest normal training difference grew from 15.49 pixels at that strip to 25.09 at the farthest one. Randomly exchanging the second ends between healthy training photos left no selected relationship in either run.

PathNet learns the range of normal paths from each end separately. When positions disagree it highlights the union of those plausible paths. A separate check highlights visible connecting material when its median thickness exceeds all healthy training and validation measurements. The cutoff was 14 pixels. We calibrate on 60 additional healthy photos and preserve any existing warning. Only connectors qualified among the five products.

## How much did each step help?

Each pair shows seeds 42 and 7. A hit means at least one annotated pixel overlapped the prediction.

| Connector method | Logical hits of 108 | Mean logical Dice per photo | Pooled logical Dice |
|---|---:|---:|---:|
| Previous | 87 / 87 | 60.74 / 60.57% | 86.65 / 86.69% |
| Add surplus material | 90 / 91 | 63.158 / 63.792% | 86.869 / 86.970% |
| Add direct distance at the selected strip | 103 / 104 | 73.216 / 73.750% | 89.554 / 89.602% |
| Use neural prediction at the selected strip | 103 / 104 | 73.216 / 73.750% | 89.554 / 89.602% |

The distance control uses the largest healthy difference, 15.57 pixels, with the same strip and path network. It matched neural scoring on the accepted cases. The evidence supports measuring the relationship accurately. It does not show an advantage for neural scoring over subtraction.

All 13 mismatches recovered in both runs. For example, on photo 086 the first run went from an empty prediction to 17,610 overlapping pixels out of 21,717 annotated. The surplus check recovered three and four other photos. On 049 the first run retained a misplaced 832-pixel warning, illustrating a cost of protecting existing predictions. No healthy or structural predictions changed.

The strip sampling, visibility checks, surplus rule and decision to preserve prior masks are engineered. Test failures informed this work. Independent generalization remains untested.

## Reproduce

The report reads saved counts. Pass the connector root as an argument to regenerate them. The check refits this stage across all five collections. The optional live runner refits the full stack separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_attachment_report
python -B -m normal_parts.shared_attachment_control .artifacts/five/splicing_connectors
for seed in 42 7
do
  python -B -m normal_parts.shared_attachment_check "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_attachment_live .artifacts/five/splicing_connectors "$seed"
done
python -B -m unittest tests.test_shared_attachment
```
