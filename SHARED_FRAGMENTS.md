# Learning to fill in a broken part

The [repeated regions](SHARED_TERRITORIES.md) and [boundary detector](SHARED_SEAMS.md) found part of every logical pushpin defect. Physical damage still overlapped only 38 / 37 of 81 photos. On structural photo 000 the first run highlighted 354 pixels, but only 42 belonged to the annotated damage. The surviving piece can look unusual even when the missing piece is what matters.

## Where the training examples come from

The detector starts with the number of repeated regions and the colors associated with their normal contents. It estimates a color contrast threshold at one third of the median channel range among the selected healthy pixels. We take the largest connected colored regions up to the learned count, measure their sizes and choose one of typical size from each healthy training photo.

For orientation we line up the longest axis of each example and turn the brighter continuation to the right. The median aligned image supplies a colored body and a bright extension beyond it. This adapts the [earlier fragment experiment](SHARED_CELL_DETAIL.md) to automatically discovered regions. The procedure receives no divider coordinates, object dimensions or product names. It assumes similarly sized, strongly colored components with a consistent principal axis and a brighter extension. A size guard bounds the cost of the rotation search.

## Learning to predict missing pixels

We hide one side of each aligned example at a random position. A small neural network with 64 hidden units sees the surviving color contrast and predicts which pixels belong to the hidden part. The target includes the bright extension when it falls on the hidden side. The training images are healthy. Defect masks enter evaluation only.

At inspection time we consider the smallest of the expected number of colored components. Its area must exceed a quarter of the typical area and fall below both 80% of that area and the smallest healthy example. We compare it with simulated breaks at five-degree intervals. A bright continuation relative to its immediate surroundings supports orientations where that continuation should still be attached. A match above 0.75 supplies the alignment for completion. The template control fills in the missing portion of the median shape directly. The neural version predicts from the actual aligned fragment.

An earlier trial calibrated the match threshold using a large healthy example that resembled an almost complete fragment. That suppressed most true breaks. We moved healthy calibration to the size check. The current detector examines one candidate and replaces the previous mask when it succeeds, so simultaneous defects can be lost. The size fractions, alignment rules and score thresholds are engineered. We inspected benchmark errors during development. These are retrospective results.

## Pushpin results

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel overlapped the damage.

| Method | Structural Dice | Mean Dice per damaged photo | Damage hits out of 81 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 46.432 / 46.620% | 28.744 / 29.111% | 38 / 37 | 86.235 / 86.329% |
| Aligned template | 54.555 / 54.703% | 37.643 / 38.044% | 46 / 45 | 86.313 / 86.407% |
| Neural completion | 55.671 / 55.737% | 38.542 / 38.884% | 46 / 45 | 86.324 / 86.418% |

The network improved outlines over the template by 1.116 / 1.034 percentage points of pooled structural Dice. Both methods recovered the same eight additional photos in each run. In photo 000 the first network covered 434 of 534 annotated pixels with a 498-pixel mask. Logical Dice stayed at 86.731 / 86.826%, with all 91 logical cases hit. Healthy alarms stayed at 5 / 6 of 138.

The largest remaining source of error was the set of structural photos 045 through 064. These 20 photos accounted for 14,839 / 14,887 incorrectly marked or missed pixels. The dominant problem was separating additional objects from their healthy neighbors. The last 16 structural photos also had zero hits in both runs. These groupings describe errors after evaluation and are never inputs to the detector.

## Reproduction

The report repeats the layout search across all five collections. Only pushpins qualified. For that collection it refits the earlier boundary inspector and checks its pooled metrics and counts against the [previous report](SHARED_CONTRAST.md). The other collections reuse archived scores. Run from the repository root in the project Python environment.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_fragments_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_fragments_42.txt) · [Seed 7 report](shared_fragments_7.txt)
