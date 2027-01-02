# Which compartment contains each part?

The [erasure study](SHARED_DENSE_ERASURE.md) recovered all 13 missing dividers, yet the experimental detector found physical damage on only 11 / 10 of 81 pushpin trays. It measured how much color fell on either side of a boundary drawn halfway between two typical positions. One pin could contribute to both totals. On tray 007 a broken pin triggered a warning across an entire compartment. The warning covered 20,992 pixels in the first run for a 466-pixel defect.

## Learning where objects fit

We rerun the previous shared foreground detector across the five products. Only pushpins qualify for the repeated-position experiment. Its 15 positions come from the recurring foreground count in healthy photos. The two new networks learn from this collection. Neither receives a product name, hand-drawn compartments or real defect annotations.

1. Align the foreground masks using the earlier translation estimate. Sample locations from the foreground of 96 healthy training photos and compare them with locations drawn uniformly across the image.
2. Train a small classifier to tell which sample a location came from. Its three inputs are the 10th, 50th and 90th percentiles of brightness there across aligned healthy training photos. It learns which backgrounds tend to have objects moving over them.
3. Sweep the classifier threshold and keep the largest total area of 15 connected regions whose smallest area is at least half the largest. Assign each connected object to the region it overlaps most. An object outside every region counts as extra.
4. Highlight the interior of a vacant region or the objects in an overcrowded region. A component larger than 1.5 times the median healthy size also suggests touching objects. Keep the archived erasure warnings from photos with no previous occupancy warning.

The nearest-center control assigns entire objects to the earlier regions. The brightness control uses the typical median brightness of visited locations and scores similar backgrounds more highly. All three use the same whole-object counting rules.

## Learning the missing shape

We collected 1,440 healthy object crops and made 10,000 practice examples. We cut off one end along the longest axis, leaving roughly 35–90% of the body. The network sees a centered crop of the remaining silhouette and its brightness. It predicts the missing pixels on a 41 × 41 grid. We selected the score cutoff using 1,024 artificial cuts on healthy validation examples. Mean Dice on those calibration edits was 86.799 / 86.934%.

The shape prediction replaces the earlier warning when the usual number of parts is present, one is smaller than any healthy example and none exceeds the surplus limit. We repair only the smallest part. This can hide another simultaneous problem and can miss damage that leaves the body size unchanged.

## Results on 310 pushpin photos

The [replay](shared_dense_compartment.txt) reports seeds 42 and 7. Pooled Dice includes false alarms on healthy trays. A hit needs at least one correct pixel.

| Method | Logical Dice | Mean logical Dice | Structural Dice | Physical hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|
| Previous | 83.557 / 83.464% | 79.212 / 78.408% | 10.592 / 9.567% | 11 / 10 | 2 / 2 |
| Nearest center | 83.351 / 83.256% | 79.629 / 78.823% | 7.363 / 7.043% | 10 / 10 | 1 / 1 |
| Brightness | 91.048 / 90.933% | 85.298 / 84.490% | 26.542 / 25.437% | 10 / 10 | 0 / 0 |
| Learned interiors | 92.322 / 91.800% | 86.032 / 84.981% | 26.542 / 25.437% | 10 / 10 | 0 / 0 |
| Plus shape prediction | 92.322 / 91.800% | 86.032 / 84.981% | 33.910 / 33.758% | 21 / 22 | 0 / 0 |

Most of the logical improvement came from following compartment interiors. The learned score added 1.274 / 0.867 percentage points over brightness alone. The shape predictor supplied the additional physical hits.

Both final runs retained all 91 logical hits. Compared with the previous masks, logical Dice improved on 62 trays and declined on nine per run. Structural Dice improved on 14 / 16 photos and declined on 2 / 1. No previous hit was lost. On tray 007 the new prediction covered 392 / 432 pixels, raising Dice from 4.34% in both runs to 87.65 / 90.42%.

Reloading the masks gave 8,124 / 8,178 correct physical pixels among 15,048 / 15,584 predicted and 32,867 actual. Pooled combined Dice reached 91.614 / 91.086%, dominated by 2,078,659 logical defect pixels. Mean structural Dice was only 14.511 / 15.740%. Stains, bent tips and foreign objects remain important gaps. The study is retrospective and leaves the main five-product inspector unchanged.

## Reproduce

Run from the repository root in the research environment. The previous erasure archives supply the fixed divider predictions. The saved masks use half resolution, with nearest-neighbor upsampling for scoring.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.shared_dense_compartment_report "$out" "${roots[@]}" > "$out/report.txt"
diff shared_dense_compartment.txt "$out/report.txt"
for seed in 42 7
do
  cmp "shared_dense_compartment_pushpins_${seed}.txt.xz" "$out/shared_dense_compartment_pushpins_${seed}.txt.xz"
done
python -m unittest tests.test_shared_dense_compartment
```
