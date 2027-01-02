# Finding tears and cracks in packaging

The [previous inspector](SHARED_REPEAT_MARK.md) improved outlines around fruit damage. It still missed 25 / 33 of 90 damaged breakfast boxes. Two tears lay outside the fruit crops, and two narrow cracks crossed a bright divider. The earlier [outer edge model](SHARED_BORDER.md) required a visible margin on all four sides. The box reaches the top of the frame.

## Learn where the edge belongs

1. Average 96 healthy training photos and use Otsu's method to separate brighter pixels from darker ones. Scan inward from each side to the first bright pixel. The resulting line describes the edge at each position.
2. Keep sides with a visible and stable margin across at least 90% of the central three fifths. Require a standard deviation below 1.5 pixels there. Keep individual positions close to the edge with less than ten pixels of total variation across training and validation. Require at least 192 usable positions on each of at least three sides. Only breakfast boxes qualified, with the left, right and bottom edges.
3. Learn the median line. Subtract the typical shift of each new photograph, so moving the entire box slightly does not look like a tear. Early experiments allowed unstable corners to set the threshold. A single healthy displacement of 166 pixels hid both tears. Screening the positions brought the alarm threshold down to six pixels.
4. Simulate triangular cuts of varying width, depth and slope in healthy profiles. Train a one-dimensional convolutional network to estimate how much material is missing at each position. The inputs describe deviations from the median edge and from neighbors at four distances.
5. Measure the gap directly as a control. Each method must exceed its own healthy maximum rounded up, with a minimum threshold of two pixels. Keep a measured gap when the network overlaps it. Trace the area between the expected and observed edges, allowing a pixel at either end.

## Check the interior separately

A crack changes the surface inside a divider without moving the outside edge. We find areas that stayed bright in every healthy training and validation photo, then shrink this region by three pixels to avoid uncertain boundaries.

A seven-pixel morphological black hat filter measures how much darker a narrow mark is than its surroundings. We smooth that response and compare it with the healthy maximum in bright neighborhoods. We grow a candidate through connected responses above a quarter of that threshold, discard very small and very large regions, then include a seven-pixel margin. This part uses an engineered image filter and a learned normal reference.

Both checks run only on previously silent photos. They do not change existing outlines, including misplaced warnings.

## Results

Pairs show seeds 42 and 7 on the same 275 breakfast box photos.

| Check | Physical hits out of 90 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 65 / 57 | 54.152 / 48.165% | 87.921 / 87.321% |
| Median edge | 67 / 59 | 56.173 / 50.186% | 87.973 / 87.373% |
| Neural edge | 67 / 59 | 56.167 / 50.142% | 87.972 / 87.371% |
| Edge agreement | 67 / 59 | 56.173 / 50.186% | 87.973 / 87.373% |
| Interior only | 66 / 59 | 55.073 / 49.916% | 87.930 / 87.338% |
| **Edge agreement and interior** | **68 / 61** | **57.094 / 51.937%** | **87.983 / 87.390%** |

The median line alone found the same tears and slightly outperformed the network's outlines. Requiring agreement made no difference to the measured gaps here. These data support learning stable edge locations but do not establish that the additional neural check is necessary.

| Newly located photo | Annotated pixels | Highlighted pixels | Correct pixels | Dice |
|---|---:|---:|---:|---:|
| 000, divider | 352 | 439 | 328 | 82.93% |
| 001, lower edge | 394 | 341 | 331 | 90.07% |
| 002, right edge | 1,217 | 1,333 | 1,171 | 91.84% |
| 003, divider in seed 7 only | 363 | 334 | 260 | 74.61% |

Photo 003 already had a warning in the first run. No other predictions changed. Healthy alarms stayed at 1 / 3 out of 102. Logical results stayed unchanged. Combined Dice reached 88.633 / 87.375%.

The inspector still missed every damaged pixel in 22 / 29 photos. The margins, simulated cuts and crack filter rely on engineered rules. A fully missing edge or a large change in camera position could defeat these checks. Benchmark failures guided development, so a blind test remains necessary.

## Reproduction

Run from the repository root with the five extracted collections.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_trim_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_trim_${seed}.txt" -
done
```

The command refits the previous inspector on eligible collections. Recorded runs used saved breakfast box masks after refitting the paired mark check and verifying the previous scores. Each run fitted the edge model and interior reference from 96 training and 62 validation photos. A second fit recorded changed pixel counts for a separate recalculation of every report metric. The four ineligible products retained their archived scores.

The [seed 42](shared_trim_42.txt) and [seed 7](shared_trim_7.txt) reports use the [connector report format](SHARED_CONTACT_PATH.md).
