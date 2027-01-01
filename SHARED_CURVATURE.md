# A shallow bend and weak color warnings

The [end profile check](SHARED_CHIPS.md) left one missed pushpin damage photo. In photo 067 the metal starts and ends at nearly the same lateral position but bows in the middle. A straight line still found support along 93% of its length. The previous cutoff was about 84%, so this tip passed as intact.

## Following material along its length

We reuse the [color discriminant](SHARED_RIDGE.md) learned from healthy extensions. For each well-aligned body we choose the end with more evidence for a line. Dynamic programming finds a path through strong color responses. It rewards a three-pixel-wide response and penalizes abrupt sideways jumps. We measure how far the average position over the middle third lies outside the interval connecting the averages over the first and last sixths. A straight tilted tip can change position without leaving that interval.

The largest excursion on healthy training and validation examples was zero. Photo 067 measured 1.6 pixels. The projection between the tracked path and the expected straight axis marked 167 pixels, 145 of them correct out of 170 annotated pixels.

## Checking color evidence independently

The remaining healthy warnings were small and came from the neural color detector. We fit a second palette on the first 48 healthy training photos. On the other 48 and all healthy validation photos we measure the sum of squared distances to the palette after smoothing. We keep weak color predictions only when this energy reaches twice the largest healthy value. The check applies only when the entire earlier mask equals the neural color prediction. It leaves small mechanical warnings alone.

Both checks operate on warnings smaller than a tenth of a typical body, including empty masks. The search cost, response cutoffs, size rules and energy multiplier were chosen during retrospective development. A faint real stain could be suppressed. The result requires blind confirmation.

## Results

The checks corrected different errors. The curve located the final missed damage photo. The color check removed five and six healthy warnings, totaling 79 and 75 pixels respectively. The logical predictions were unchanged. Their pooled Dice rose slightly because the calculation also includes false positives on healthy photos.

| Structural pixel count | Seed 42 | Seed 7 |
|---|---:|---:|
| Annotated | 32,867 | 32,867 |
| Predicted | 31,378 | 31,283 |
| Correct | 27,325 | 27,351 |

The first run cleared 85% by only 0.065 percentage points. All 81 damaged photos and 91 logical photos had at least one correct pixel in both runs. One damaged photo (070) still scored below 50% Dice in each run. No healthy pushpin photo triggered a warning out of 138 tested.

Each pair lists seeds 42 and 7. Both corrections were needed for the first run to clear 85% structural Dice.

| Method | Structural Dice | Mean Dice per damaged photo | Good photos flagged |
|---|---:|---:|---:|
| Previous | 84.730 / 84.942% | 79.180 / 79.379% | 5 / 6 |
| Color only | 84.834 / 85.041% | 79.180 / 79.379% | 0 / 0 |
| Curve only | 84.961 / 85.172% | 80.242 / 80.441% | 5 / 6 |
| Both | 85.065 / 85.272% | 80.242 / 80.441% | 0 / 0 |

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_curvature_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_curvature_42.txt) · [Seed 7 report](shared_curvature_7.txt)
