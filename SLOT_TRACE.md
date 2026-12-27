# Following a bent tip without following the tray edge

After [narrowing colour warnings](SLOT_TINT.md), the detector sometimes followed the metal tip onto a bright divider. On tray 066 it marked 387 pixels in the first run, of which 169 overlapped the defect. The new trace marks 233 pixels with 185 correct.

## What changed

Estimate stationary features from the median of every fifth good training photo and separate bright regions using Otsu's threshold. Align this background with each candidate. Starting near the direction predicted by the earlier neural model, follow connected pixels of familiar extension colours outside bright stationary regions. Bound the number of growth steps using the typical extension length. Adjust the expected direction with the median displacement observed near the base, limited to two pixels. Mark both the observed and expected paths from the point of divergence.

This reuses the learned shape, colour distribution and direction network. Growth, width and correction limits remain engineered. The live predictor changes only an exact match to the previous extension mask. The replay verifies previous area and overlap counts, which alone cannot establish pixel identity.

## Results

Pairs show seeds 42 and 7. Both controls use bounded growth and the revised mask widths.

| Method | Pushpin structural Dice | Mean Dice per damaged photo |
|---|---:|---:|
| Previous | 84.03% / 84.26% | 78.84% / 78.87% |
| Without stationary background filter | 84.67% / 85.07% | 79.86% / 80.15% |
| Without direction adjustment | 84.86% / 85.09% | 79.95% / 79.94% |
| Both corrections | 85.17% / 85.61% | 80.50% / 80.83% |

Of 32,867 marked pixels, the runs covered 28,256 and 28,279 while predicting 33,484 and 33,197 pixels. Both runs passed 85% pooled structural Dice. Of 15 changed trays, 13 improved in each run. Dice decreased on 077 and 079 at seed 42 and on 072 and 079 at seed 7. Tray 067 still had no overlap. Neither run changed logical or good-image predictions.

Both seeds used the same benchmark. The first run cleared the target by just 0.17 percentage points. Test failures informed the design, including comparisons of width and direction adjustments. These runs cannot establish blind generalization.

## Reproduction

The first command replays all 1,568 photos per seed. The other four collections retain their earlier predictions since only pushpins qualified for the recurring component model. Fresh pushpin training reproduced byte-identical candidate archives to evaluation with the cached normal component models at both seeds.

```sh
python -m normal_parts.slot_trace_results
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_trace_check .artifacts/five/pushpins "$folder" "$seed"
done
python -m normal_parts.slot_trace_results "$folder"
python -m unittest tests.test_slot_trace tests.test_slot_tint tests.test_slot_boundary tests.test_slot_profile tests.test_slot_repair tests.test_slot_pair tests.test_slot_surface tests.test_axis_completion
```
