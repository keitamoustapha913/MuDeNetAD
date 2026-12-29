# Which local combinations of color and texture are unusual?

The [component count model](SITE_MIX_RANGE.md) left 21 and 22 of 90 damaged breakfast boxes with no overlap. Several unfamiliar objects appeared inside compartments where the individual food pieces move. Position alone cannot say what a normal patch should look like.

## Learning from normal patches

With `--material-reconstruction`, each discovered material region has its own denoising autoencoder. The network receives averages of three color channels, edge strength and fine detail over windows of 9, 17 and 33 pixels. It learns to recover those 15 values from a noisy input through six hidden values. It trains only on healthy training photos. It receives no defect masks, material names or compartment coordinates.

We exclude a narrow band near the region boundary, average reconstruction errors over a seven-by-seven neighborhood on a quarter-resolution grid and record the highest response on training and validation photos. When the original prediction is empty, a higher peak triggers a warning. We follow the connected area above the midpoint between the peak and the region median. The smoothing and boundary rules are engineered. We compared several widths and outline cutoffs on this benchmark.

## What did training add?

We compared the same features and outline procedure with a randomly initialized network and with distance from the normal mean adjusted for correlations between features. Each control used its own healthy maximum. The table counts newly localized damaged photos at seeds 42 and 7.

| Method | Seed 42 | Seed 7 |
|---|---|---|
| Untrained network | 025 | 025 |
| Statistical distance | 025 | 025, 042 |
| Trained network | 025, 041 | 025, 041, 042 |

Only the trained network found 041 in both runs. The statistical method outlined 025 more accurately at 86.37% Dice against 85.05% and 84.60%. Smaller smoothing windows on the trained model also raised a false alarm on healthy photo 029 at seed 42. The selected setting added no healthy alarms.

| Breakfast box metric | Previous, seeds 42 / 7 | Updated, seeds 42 / 7 |
|---|---:|---:|
| Structural misses | 21 / 22 | 19 / 19 |
| Mean structural Dice per photo | 56.01 / 54.93% | 57.76 / 57.04% |
| Pooled structural Dice | 89.193 / 88.437% | 89.304 / 88.509% |
| Healthy alarms out of 102 | 1 / 0 | 1 / 0 |

The [paired counts](site_material_reconstruction_counts.csv) retain all nonempty predictions from the [fresh baseline](site_mix_range_counts.csv). Only breakfast boxes selected this model. Use the [shared evaluation command](SITE_INVENTORY_TOTALS.md#reproduction) to train from scratch. These results remain retrospective.

A second fit of the reconstruction networks reproduced every reviewed mask pixel for pixel at both seeds using the same discovered regions. This checks the new stage separately. The complete pipeline was last retrained through the preceding component count stage for breakfast boxes.
