# Detecting changes in surface shading

The [previous inspector](SHARED_CONTACT_PATH.md) missed every damaged pixel in 29 / 38 of the 90 damaged breakfast boxes. Several misses were small cuts or indentations. A pasted patch can replace the original texture, while a dent can leave it visible. We tested whether keeping that texture during training would help.

## Experiment

- Use the existing [item discovery and patch network](SHARED_SURFACE_SWAP.md) with the first 96 healthy training photos and 62 healthy validation photos. The detector groups recurring items by appearance. It receives no fruit names or manually drawn boxes.
- Change the brightness inside an irregular area on a healthy crop. Add a light or dark rim and a small color shift. The area supplies a training mask. The soft transition can extend past that mask.
- Train the same network for 650 steps on either those examples or the previous pasted patches. Compare each location with its average response on healthy items of the same group. Smooth the difference over a seven by seven window and require it to exceed the largest healthy response for that group.
- Apply the new check only when the previous mask is empty. Grow an outline through connected pixels with a positive smoothed response. The inspector uses only the shading network. The report also trains the patch control.

## What changed

Pairs show seeds 42 and 7. Both runs use the same test split.

| Measurement | Previous | Shading with local comparison |
|---|---:|---:|
| Physical hits out of 90 | 61 / 52 | 62 / 53 |
| Mean structural Dice per damaged photo | 51.080 / 44.562% | 51.782 / 45.341% |
| Pooled structural Dice | 87.883 / 87.268% | 87.898 / 87.287% |
| Pooled combined Dice | 88.610 / 87.347% | 88.614 / 87.351% |
| Healthy alarms out of 102 | 1 / 3 | 1 / 3 |

An independent replay from saved crop responses found exactly one changed prediction per run. Both located the cut on photo 073. Of 1,043 annotated pixels, the new outlines covered 592 / 683 and highlighted 831 / 904 pixels in total. That gives 63.18 / 70.16% Dice on this photo. Logical predictions stayed unchanged.

At equal training steps, the patch control with the same local comparison found zero / two additional damaged boxes and raised one / eleven additional healthy alarms. The shading network without subtracting the healthy average recovered photo 073 only in the first run. The two runs provide evidence about one cut. They cannot establish that the approach works for dents in general.

## Where the remaining misses occur

We intersected the discovered square crops with the annotated defects after evaluation. Even a single overlapping pixel counts as coverage.

| Reason the remaining damage escaped the check | Seed 42 | Seed 7 |
|---|---:|---:|
| An earlier misplaced warning prevented another inspection | 0 | 5 |
| No crop touched the defect on a silent photo | 7 | 11 |
| A crop touched the defect but the check remained silent | 21 | 21 |
| Total misses | 28 | 37 |

We then allowed every positive region through, ignoring the alarm threshold. The outline rule still requires a positive response after smoothing. In **17 of those 21 photos in each run**, even this generous outline missed the entire defect. Lowering the alarm threshold alone could therefore recover at most four more photos per run. The next experiment should test how the network represents local marks near normal features such as stems. The check still relies on engineered item discovery and a manually chosen simulation. Test examples informed development. Blind performance remains unknown.

## Reproduction

Run from the repository root with the five extracted collections.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_relief_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_relief_${seed}.txt" -
done
```

The command writes the miss breakdown to standard error. It refits the previous inspector for eligible products. For the recorded comparison we reused previous breakfast box masks after replaying the presence check and verifying the six baseline report fields. We refit both surface networks from healthy photos. The four ineligible collections retain their archived scores.

The [seed 42](shared_relief_42.txt) and [seed 7](shared_relief_7.txt) reports use the [connector report format](SHARED_CONTACT_PATH.md). The patch control and final shading model use the same relative score. The raw and wide controls use three and seven pixel smoothing without subtracting the healthy average.
