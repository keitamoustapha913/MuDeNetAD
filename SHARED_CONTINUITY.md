# Finding a break between two correctly attached ends

The [attachment model](SHARED_ATTACHMENT.md) recovered mismatched ends. It still missed four disconnected wires in each run. Both ends can be in the right place while a break, a step or an overlap interrupts the path between them.

## What the normal images tell us

Only the connectors qualified for this check across five collections. The detector estimates the dominant color between two recurring regions by finding the strongest color in each column and taking the median color direction. That lets it follow both faint blue and vivid red connections. A moving median suppresses isolated background pixels. We interpolate the center across a gap while preserving the measured zero thickness.

The training images supplied a typical width of 10 pixels. Away from the attachments, the 360 healthy training and 60 validation photos showed widths of 5 to 11 pixels and center changes of at most 2 pixels per column. A short cluster of unusual columns marks a possible interruption. The procedure requires visible context on both sides. It estimates the missing area from the neighboring centers and the typical width. On long overlaps it separates excess material from the expected path when the two sides line up.

A new warning can replace an existing one when the path loses both its familiar material and most color strength, or when extra material connects two visibly displaced fragments. Otherwise the detector only fills empty predictions. This is a statistical check with manually designed measurements and rendering rules.

## Does a neural classifier improve the result?

A three-layer convolutional network trained on healthy profiles with simulated jumps, thinning and thickening. We calibrated its largest response on the unedited healthy training and validation profiles. Both methods use the same outline rules. Each pair shows seeds 42 and 7.

| Connector method | Logical hits of 108 | Mean logical Dice per photo | Mean structural Dice per photo | Healthy warnings of 119 |
|---|---:|---:|---:|---:|
| Previous | 103 / 104 | 73.216 / 73.750% | 59.412 / 57.465% | 1 / 0 |
| Healthy ranges on empty predictions | 107 / 108 | 76.215 / 76.749% | 61.503 / 59.556% | 1 / 0 |
| Neural classifier with replacements | 106 / 108 | 76.889 / 78.217% | 61.567 / 59.601% | 3 / 0 |
| Healthy ranges with replacements | 107 / 108 | 77.762 / 78.509% | 61.503 / 59.556% | 1 / 0 |

We kept the healthy ranges. They recovered four logical misses and two physical misses per seed without new healthy warnings. They also improved the outline on logical photo 006 from 34 correct pixels in a 20,487-pixel warning to 1,174 correct pixels in a 1,211-pixel warning. The annotation covers 1,210 pixels. Logical photo 011 regressed by 3.8 / 3.1 percentage points. Overall, 13 of the 14 changed photos improved in each run.

Across 561 logical photos, mean Dice rose from 79.637 / 79.402% to 80.512 / 80.318%. This average gives equal weight to each defective photograph. Breakfast boxes, screw bags and connectors still score below 80% individually. These results are retrospective. Reviewing test failures informed the design, and the synthetic classifier has no demonstrated advantage here.

## Reproduce

The report reads saved counts. Supply the connector root as its argument to regenerate them. The check refits this stage and the neural control on healthy data across all five collections. The optional live runner refits the full stack without the control.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_continuity_report
for seed in 42 7
do
  python -B -m normal_parts.shared_continuity_check "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_continuity_live .artifacts/five/splicing_connectors "$seed"
done
python -B -m unittest tests.test_shared_continuity
```
