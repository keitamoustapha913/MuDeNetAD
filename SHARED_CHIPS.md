# Learning how much material belongs at each end

The [refined fragment detector](SHARED_REFIT.md) left four damaged photos completely missed. On photos 005 and 011 the damaged ends still looked wide enough to count as healthy when both ends were pooled. Aligning each body by its expected extension showed that the end next to the metal normally contains more colored material than the opposite end.

## How the check works

We orient well-matched components using the [learned extension direction](SHARED_ENDS.md) and sample each at native resolution. Crop sizes and end windows scale with the learned body. From healthy training examples we estimate the median width at each position and the width across the middle. At either end we sum the width above this middle value. The minimum healthy excess across training and validation was 11 pixels at one end and 60 at the other.

We review only predictions smaller than one tenth of a typical colored body. When an end falls below its own minimum we project the corresponding wide part of the median profile. Removing material moves the center of the surviving component. We estimate the offset from the lost area times its distance from the center, divided by the remaining area.

A divider can obscure a healthy end. We keep the original prediction if the median intensity just beyond that end exceeds the brightness threshold learned by the fragment model. The relative sampling windows and visibility rule are engineered. Test errors informed development.

## Results

The unguarded check marked 147 pixels on healthy photo 032. The visibility check prevented this false alarm. On damaged photos 005, 011 and 024 the centered outline left 151, 113 and 139 wrong pixels. Adjusting for the missing material reduced those counts to 119, 66 and 82. The complete check changed only these three damage photos in each run. Both runs overlapped 80 of 81 damaged photos. Photo 067 still had no overlap.

Each pair lists seeds 42 and 7. The unguarded comparison includes the position adjustment. The centered comparison includes the divider check.

| Method | Structural Dice | Mean Dice per damaged photo | Good photos flagged |
|---|---:|---:|---:|
| Previous | 84.183 / 84.400% | 76.424 / 76.623% | 5 / 6 |
| Unguarded | 84.536 / 84.747% | 79.180 / 79.379% | 6 / 7 |
| Centered | 84.518 / 84.730% | 78.704 / 78.903% | 5 / 6 |
| Both checks | 84.730 / 84.942% | 79.180 / 79.379% | 5 / 6 |

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_chips_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_chips_42.txt) · [Seed 7 report](shared_chips_7.txt)
