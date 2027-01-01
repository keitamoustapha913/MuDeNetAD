# Does boundary correction transfer between products?

The [earlier comparison](BOUNDARY_AFFINITY.md) chose a conservative removal rule after reviewing pushpin and connector results. Here we keep that rule fixed and change which normal crops the neural classifier sees. It can remove marked pixels within three pixels of a boundary if their predicted membership falls below 0.05. It cannot issue new warnings.

## Training sets

The [experiment](boundary_transfer.py) trains one shared classifier on juice bottles, breakfast boxes and screw bags. The same weights inspect both held-out products. A second comparison adds the other held-out product to training. A third includes all five. For each training seed the three source collections contribute identical crops across all comparisons. The two additional collections each have their own reproducible draws. The five-product crop draws therefore differ from the earlier experiment. The optimizer step count stays fixed as data volume changes.

| Boundary fit | Training materials | Normal crops |
|---|---|---:|
| Three | Bottles, boxes and bags | 864 |
| Four | The same three plus the other target | 1,152 |
| Five | All five collections | 1,440 |

All comparisons use the same verified seed-42 inspector masks. The upstream detector learns from healthy target images. The removal cutoff was informed by previous results on both targets. This experiment evaluates transfer of the fitted boundary classifier on a development benchmark. A genuinely blind evaluation of the whole system remains open.

## Reproduction

Use the ordered [product directories](LIVE_INVENTORY.md) and [verified mask archives](BOUNDARY_AFFINITY.md#reproduction). Archive order determines the independent crop draws for the two controls.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_transfer "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{4,3}.xz
done | cmp - boundary_transfer_results.txt
python -B -m unittest tests.test_boundary_transfer tests.test_boundary_affinity tests.test_completion_compare
```

## Results on 622 photographs

The [measurements](boundary_transfer_results.txt) list the training seed, three source categories, fourth source, target category, inspector seed, number of photographs changed by any option, then scores and change counts. Each pair below lists seeds 42 and 7 for the boundary network.

| Collection and fit | Pooled logical Dice | Pooled physical Dice | Mean physical Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|
| Connectors, prior | 95.83 | 89.38 | 73.41 | 95.48 |
| Connectors, three | 96.05 / 96.06 | 89.61 / 89.60 | 73.57 / 73.55 | 95.70 / 95.71 |
| Connectors, four | 95.94 / 96.01 | 89.53 / 89.59 | 73.55 / 73.58 | 95.59 / 95.66 |
| Connectors, five | 95.94 / 95.95 | 89.49 / 89.58 | 73.54 / 73.62 | 95.59 / 95.61 |
| Pushpins, prior | 94.29 | 85.16 | 80.65 | 94.15 |
| Pushpins, three | 94.63 / 94.63 | 84.73 / 84.80 | 80.05 / 80.20 | 94.47 / 94.47 |
| Pushpins, four | 94.65 / 94.52 | 84.89 / 84.79 | 80.25 / 80.05 | 94.49 / 94.37 |
| Pushpins, five | 94.55 / 94.58 | 84.96 / 85.15 | 80.34 / 80.55 | 94.40 / 94.43 |

The shared three-source network improved 44 and 43 connector damage outlines and worsened 9 and 12. It improved only 9 and 12 pushpin damage outlines and worsened 30 and 25. Every fit retained the same number of overlapping photographs. All six fits improved pooled logical and combined Dice on both products, while five of six missed the physical target on pushpins.

The five-source control with a new crop draw reproduced neither of the earlier gains in mean physical Dice on pushpins. The conservative cutoff is sensitive to training data. The original integrated inspector remains unchanged.
