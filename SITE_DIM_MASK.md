# Learning how far a faint object extends beyond its texture

The [dim part detector](SITE_DIM_SPAN.md) recognized the repeating surface on bag 067. Its strongest repetitions ended before the wider attachment, leaving much of the 4,957-pixel object outside the warning. Enlarging the entire warning also marks more background on the opposite end.

## Training on healthy photos

The optional `--dim-mask` network learns to predict the entire faint part from an approximately aligned crop. It uses the two templates and the bank of 166 aligned pairs already discovered by the dim part detector. It overlays one part on a crop from each of 360 healthy training photos. Opacity varies from 12% to 48%. The simulation varies brightness, scale, position, tilt and which end faces left. It uses the transformed healthy silhouette as the training target.

A convolutional network combines brightness, signed local detail and the magnitude of that detail. Dilated filters let it use context beyond a single thread. We compare seven thresholds from 0.1 to 0.7 on 60 synthetic overlays on healthy validation backgrounds, averaging forward and reversed predictions. Both fits selected 0.4. Pooled synthetic calibration Dice was 77.44% and 79.64%. These backgrounds are separate from training, but the source parts come from the training bank.

At inspection we use the main axis of the texture warning and average both directions at three angles each. We add predicted pixels only when the original dim warning remains unchanged after later reviews. This cannot recover an entirely missed object. The crop size, simulation, two-template assumption and decision to preserve the texture warning are engineered.

## Comparison on real photos

We refit the network twice per seed. The second fits exactly reproduced the weights. We replayed the dim detector on eligible inputs from the 341-photo screw-bag evaluation and checked that its original predictions matched the stored stage outputs. The other stages were reused. Only photo 067 changed in either run.

| Method on photo 067 | Seed 42 Dice | Seed 7 Dice |
|---|---:|---:|
| Original texture warning | 64.82% | 65.51% |
| Expand three pixels | 61.72% | 62.45% |
| Expand five pixels | 60.03% | 60.61% |
| Network alone | 72.94% | 73.21% |
| Keep warning and add neural prediction | 74.80% | 75.71% |

All uniform expansions from one through five pixels reduced Dice. The learned addition recovered 774 of 900 added pixels in the first run and 967 of 1,380 in the second.

| Screw bags | Seed 42 | Seed 7 |
|---|---:|---:|
| [Previous structural Dice](SITE_OUTLINE_CORE.md) | 77.904% | 78.769% |
| Revised structural Dice | 78.192% | 79.053% |
| Mean structural Dice per damaged photo | 69.493% | 69.958% |
| Combined Dice | 88.785% | 90.047% |

Logical and healthy predictions were unchanged. Six damaged bags still had zero overlap per run. This result depends entirely on one real example inspected during development. Repeated training establishes reproducibility on that example. Generalization to other faint parts is unknown.

Run `python -m unittest tests.test_site_dim_mask` and compare the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--dim-mask`, retaining `--dim-span` in both runs.
