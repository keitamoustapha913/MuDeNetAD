# Finding a narrow reflection on a smooth surface

Two large missed defects in breakfast boxes 006 and 022 have faint reflections between the fruit and the wall of the tray. On 006 the marked area covers 14,560 pixels. On 022 it covers 8,878. A comparison of brightness against normal photographs did not reliably separate those areas from shadows cast by moving fruit.

## Training

We sample 17 pixels across a bright ridge in each of four possible directions, taking the direction with the strongest contrast against both sides. A small neural network sees the average color and the deviation of each sample from that average. Its task is to distinguish naturally occurring profiles from synthetic ones. For each normal training photograph we draw up to 384 normal profiles with replacement and add synthetic highlights of varying widths, brightness and tint to 256 randomly located profiles. Training emphasizes the 128 hardest normal examples in each batch of 512 normals and 128 edits.

## Why require a continuous reflection?

A single bright point can be ordinary glare. We look at 13 parallel profiles along the proposed ridge. We measure how much brighter each profile's center is than the brighter of its two sides. The lower quartile, clipped at zero, weights each network's positive score. We average two networks, sum the evidence inside a moving 41 by 41 window and compare its maximum to the largest value on good validation photos. No product label, supplied object coordinates or real defect masks enter this training procedure.

The direction of the strongest cluster determines the orientation of a search window. We follow colors similar to its center region, treating changes in brightness separately from color. This gives a rough outline of the surface around the highlight. On highly textured material this can spill over into unrelated parts. On breakfast box 043 the initial outline covered only four marked pixels out of 7,879 predicted. We only allow this expansion on a low-contrast surface where the 90th minus 10th brightness percentile is below half the median. Existing predictions never change.

The window sizes, contrast test, synthetic task and outline rules were designed by hand after examining benchmark failures. The same procedure runs on all products. The word reflection describes a visible cue and does not establish what caused the defect.

## Results across five products

We trained two pairs of networks separately on each product, using the same procedure. We replayed archived pixel counts for earlier stages. A proposal only takes effect when the earlier prediction was empty. Across all ten refits after adding the contrast check, the calibration values and pixel counts for every preexisting variant matched the original run.

| Fresh comparison, starts 42 and 7 | Pooled structural Dice | Mean structural Dice per damaged photo | Complete misses | Good photos with alarms |
|---|---:|---:|---:|---:|
| Previous inspector | 86.614% | 66.964% | 56 | 12 |
| Profile scores alone, small window | 86.306% | 67.142% | 52 | 24 |
| With reflection continuity, small window | 86.518% | 67.133% | 52 | 16 |
| Expand by color | 86.094% | 67.231% | 52 | 16 |
| Expand only on low-contrast surfaces | 86.778% | 67.220% | 54 | 12 |
| Same contrast check, starts 13 and 31 | 86.771% | 67.214% | 54 | 12 |

The final rule sacrificed two weak overlaps and a small amount of mean Dice in the first pair to avoid false alarms and excessive outlines. Both pairs changed only breakfast boxes 006 and 022. The first pair covered 6,746 of 14,560 marked pixels on 006 with 9,150 predicted. On 022 it covered 4,635 of 8,878 pixels with 8,354 predicted. These partial recoveries leave substantial boundary errors.

Breakfast-box mean structural Dice went from 48.955% to 50.185% and 50.154% respectively. Pooled structural Dice reached 87.717% and 87.705%. The first screw-bag comparison reached 86.850% and 86.843% pooled structural Dice across products. Both main groups still met the 15 pooled goals. The unchanged logical results and false alarms apply to this retrospective benchmark. Earlier stages were not retrained.

## Reproduction

The integrated implementation is `normal_parts.luster.LusterInspector`. The first command replays the saved proposals. Summary arrays report pooled logical, structural and combined Dice, mean structural Dice, physical misses, good-photo alarms, mean logical Dice and logical misses. The remaining commands run the tests and regenerate the measurements.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.luster_results
python -m unittest tests.test_luster tests.test_scale_coherence tests.test_companion tests.test_local_hollow tests.test_path_shift tests.test_filament tests.test_attachment_extent
out=$(mktemp -d)
python -m normal_parts.luster_check "$out" .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors ~/Downloads/juice_bottle .artifacts/five/pushpins .artifacts/cross/screw_bag
python -m normal_parts.luster_results "$out"
```
