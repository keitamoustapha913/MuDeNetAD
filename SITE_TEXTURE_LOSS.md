# Can the detector outline a smooth object in rough material?

The [material reconstruction model](SITE_MATERIAL_RECONSTRUCTION.md) left 19 of 90 damaged breakfast boxes unmarked or marked in the wrong place at each seed. In photo 026, a smooth brown object had a familiar color. Its average edge strength over 17 pixels dropped to 5.75, below the lowest corresponding healthy values of 12.56 and 15.77 in the discovered region. Using that measurement alone also flagged a healthy photo at each seed.

## Detecting and drawing the change

For each learned material, measure the negative log of the geometric mean of local edge strengths at three scales. Average over a five-by-five neighborhood on a quarter-resolution grid. Require a stronger peak than any on healthy training or validation photos in the same region. The previous stages must have returned an empty mask. Smaller neighborhoods produced healthy alarms during development.

The direct control follows the connected area above the midpoint between the peak and the usual response in that photo. The learned alternative trains a convolutional network on 512 synthetic edits to normal crops. We partially cover each crop with a smooth ellipse or rotated rectangle. The generated mask teaches the network how color differences, fine detail and distance from the center relate to the boundary. In a new photo we keep the predicted component containing the peak.

The network learns the outline. The smoothing scales, synthetic shape family, requirement for a central component and alarm rule are engineered. We tried a learned warning using simulated feature attenuation. It missed the real example. A learned weighting of edge strengths offered no additional real detections over equal weights.

## Real photos

Both methods changed only photo 026. It contains 2,293 annotated pixels.

| Method | Predicted pixels | Correct pixels | Dice |
|---|---:|---:|---:|
| Direct, both seeds | 1,088 | 1,088 | 64.36% |
| Learned, seed 42 | 1,956 | 1,862 | 87.64% |
| Learned, seed 7 | 1,812 | 1,740 | 84.77% |

The [paired counts](site_texture_loss_counts.csv) retain all nonempty [previous predictions](site_material_reconstruction_counts.csv). Fitting the new stage twice reproduced every reviewed mask at both seeds. Pooled structural Dice reached 89.375% and 88.577%. Mean structural Dice per damaged photo rose from 57.76% and 57.04% to 58.73% and 57.98%. Both seeds still miss 18 of 90 damaged boxes. Healthy alarms remain one and zero of 102. Other products retain their preceding evaluations.

## Simulated changes

For each of 62 validation images, add a new synthetic change inside each of three learned regions. Run only the texture check. Count missed edits as zero Dice.

| Seed | Direct hits | Learned hits | Direct mean Dice | Learned mean Dice |
|---|---:|---:|---:|---:|
| 42 | 73/186 | 73/186 | 25.65% | 37.17% |
| 7 | 67/186 | 67/186 | 22.91% | 33.99% |

The learned boundary improved average overlap. The shared alarm still missed most edits. These edits use the same generator family as training and the underlying healthy images helped set the alarm limits. The benchmark also guided the investigation. Neither result measures independent generalization.

Use the [shared evaluation command](SITE_INVENTORY_TOTALS.md#reproduction) with `--texture-loss learned` or `--texture-loss direct`. To repeat the synthetic comparison run `python -m normal_parts.site_texture_loss_check .artifacts/cross/breakfast_box`.
