# When a familiar part is the problem

The [previous detector](MOBILE_RESIDUE.md) learned to ignore the edges of familiar parts. That helped find foreign material. It could also hide an extra part when it looked just like a normal one.

## Is there too much familiar material?

We compare the neural segmentation with the silhouettes projected from the normal inventory. On the 60 validation bags we measure two maxima.

| Normal maximum in pixels | Seed 42 | Seed 7 |
|---|---:|---:|
| Total segmented area after excluding compact parts | 5,986 | 7,038 |
| Largest group outside the projected outlines and their margin | 2,106 | 2,220 |

Both quantities must exceed their normal maxima. We skip the inventory correction when the previous texture check sees an unusual surface. An additional part can be indistinguishable from another of the same length. When the two projected parts are separate, we compare their spans with that of the extra region and mark the closest pair. Otherwise we mark the visible neural segmentation. This uses the existing mobile detector's two-part assumption.

## Can colour narrow a warning?

If the texture check sees an unusual surface, we consult the [colour models](COLOUR_SUPPORT.md). Both colour masks must exceed their own normal validation maxima. The histogram mask must have at least half the area of the neural colour mask and the existing warning must be more than twice the neural mask's area. We use the neural colour region with a six-pixel margin. This compares areas only. It does not require the two colour masks to intersect.

Only two physical cases triggered this correction in either run. Neither was a complete miss. On bag 057 the previous warning covered 1,309 of 5,613 marked pixels. The correction covered 4,843 and 4,711. On bag 073 coverage rose from 80 of 2,663 to 2,660 and 2,658, with some excess area around the defect.

## Results

Pairs show seeds 42 and 7 on the same 341 test bags. The inventory controls below leave colour unchanged. The colour controls leave inventory unchanged.

| Method | Logical Dice | Structural Dice | Complete logical misses |
|---|---:|---:|---:|
| Previous | 88.00 / 89.02% | 62.26 / 62.51% | 13 / 14 |
| Fill empty predictions only | 88.25 / 89.21% | 62.26 / 62.51% | 9 / 11 |
| Always include the unassigned part in the pair | 88.58 / 89.57% | 62.26 / 62.51% | 9 / 11 |
| Compare all pairs | 88.70 / 89.63% | 62.26 / 62.51% | 9 / 11 |
| Neural colour region alone | 88.00 / 89.02% | 67.41 / 66.09% | 13 / 14 |
| Two-pixel margin | 88.00 / 89.02% | 68.10 / 66.79% | 13 / 14 |
| Six-pixel margin | 88.00 / 89.02% | 68.51 / 67.28% | 13 / 14 |
| Both corrections | 88.70 / 89.63% | 68.51 / 67.28% | 9 / 11 |

The inventory check changed eight and seven logical masks. On bag 056, pairing the unassigned part with its nearest match covered 3,133 and 3,182 marked pixels. Comparing all pairs covered 6,290 and 6,332 of 6,987. Mean logical Dice per anomalous bag reached 77.80% and 77.23%. Across all five products the corresponding means reached 81.00% and 80.54%.

There were still 21 and 20 completely missed physical defects and zero alarms on good bags. The test set informed the choice of rules, including margins. These comparisons show retrospective improvements on the same photographs. Blind evaluation and learning the decision rules remain open.

## Reproduce

From the repository root in the vision environment, replay the archived counts with `python -m normal_parts.mobile_agreement_results`. To regenerate the mobile candidates, run the following.

```bash
folder=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_agreement_check .artifacts/cross/screw_bag "$folder" "$seed"
done
python -m normal_parts.mobile_agreement_results "$folder"
```

The two independently fitted upstream models for each seed gave identical candidate counts and calibration maxima. A fresh run of `python -m normal_parts.colour_support_check .artifacts/cross/screw_bag "$folder"` also matched the bag entry in `normal_parts_colour_support.xz`. Replay uses the existing colour archive and the [previous stage](MOBILE_RESIDUE.md) for all five products. The output order is pooled logical, structural and combined Dice, mean structural Dice, physical misses, good alarms, mean logical Dice and logical misses.
