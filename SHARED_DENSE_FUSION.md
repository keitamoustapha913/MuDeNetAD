# Can one network decide which patch differences matter?

A healthy product can look different when a part moves. The [nearby search](SHARED_DENSE_NEIGHBORS.md) reduced these false differences. We trained a small network to recognize which patterns of differences look like damage. We also tested a single set of weights across all five products.

**The strongest improvement came from training on color differences for each product.** This raised the number of damaged photos with any correct overlap from 64 to 73 and 80 in the two runs. Healthy alarms rose from four to six and thirteen. Feeding the network the earlier surface features as well gave 67 and 64 hits. One shared network still missed most real damage. The main inspector stays unchanged.

## What the network sees

For each patch we compare three distances to 96 healthy training photos. The first uses the closest example at the same position. The second allows a small shift. The third adjusts for how much that location usually varies. We compute these three maps for measured color and again for the 16 early signals of the [surface network](SHARED_DENSE_TRANSFER.md).

We simulated up to six irregular changes on each of the next 96 healthy training photos, working at a long edge of 320 pixels. The first 80 teach a three-layer convolutional network to draw the changed regions. The remaining 16 per product test that skill on new photos using the same generator. Training uses the fraction of a small neighborhood covered by artificial damage. Evaluation considers at least half coverage a positive practice location. Each run uses different simulated edits and initial weights.

The network normalizes each distance using its root mean square on training examples and applies a logarithm. It learns with weighted binary cross entropy on six photos per update for 160 updates. We convert the final scores to positive values with softplus. Each method sets its alarm threshold at its own highest healthy validation score, then outlines connected areas above half that level containing an alarm.

## Does combining signals help?

The [full comparison](shared_dense_fusion.txt) uses seeds 42 and 7. A hit requires at least one correct pixel. The practice column covers 80 edited images across five products. Real hits and mean Dice cover 432 physically damaged photos, including misses. Alarms count the 575 healthy test photos with any prediction. Logical anomalies are excluded.

| Method | Practice hits | Real hits | Healthy alarms | Mean real Dice |
|---|---:|---:|---:|---:|
| Direct nearby color | 13 / 14 | 64 / 64 | 4 / 4 | 8.93 / 8.93% |
| Nearby surface features | 29 / 20 | 28 / 19 | 9 / 7 | 3.08 / 2.17% |
| Equal weighting after validation scaling | 27 / 19 | 61 / 61 | 15 / 7 | 8.36 / 8.72% |
| Network on three color distances | 33 / 32 | 73 / 80 | 6 / 13 | 9.75 / 10.81% |
| Network on three surface distances | 30 / 14 | 34 / 26 | 15 / 8 | 3.51 / 2.53% |
| Network on all six distances | 25 / 27 | 67 / 64 | 4 / 5 | 9.08 / 8.63% |

The color network found 54 of 94 damaged bottles in both runs, up from 48. On pushpins it found 10 and 13 of 81, up from three. On screw bags it found one and zero of 82, down from two. The gains do not extend to every product.

## How well do the same weights work across products?

The [shared model](shared_dense_common.txt) uses only color distances, so it needs no earlier network or checkpoint. We take four random 32 × 32 grid crops from each of the 80 simulated training images per product. A single network learns from the resulting 1,600 crops for 480 updates. Every product uses the same weights and input scaling. Each still needs its own healthy reference images and validation threshold.

For each exclusion run, we remove the target product entirely from network fitting and normalization, then train on the other 1,280 crops. The local control trains on 320 crops from the target product with the same crop size and number of updates. This controls for the training procedure, though the number of different examples varies.

| Training products | Strongest point on damage | Real hits | Healthy alarms | Mean real Dice |
|---|---:|---:|---:|---:|
| Target alone, cropped | 176 / 178 | 70 / 51 | 6 / 13 | 9.22 / 6.30% |
| All five, shared weights | 170 / 176 | 49 / 62 | 4 / 12 | 7.05 / 8.34% |
| Other four only | 174 / 165 | 53 / 56 | 5 / 7 | 7.17 / 7.79% |

On connectors the shared network placed its strongest point on damage in 36 and 37 of 85 photos. Neither run raised a correct alarm on any of them. This gap prompted a test of the threshold.

## How much does the threshold explain?

The [threshold comparison](shared_dense_limits.txt) uses one maximum per healthy validation photo and rounds each percentile up to an observed value. All rows use the same test photos and shared weights.

| Validation cutoff | Real hits | Healthy alarms | Mean real Dice |
|---|---:|---:|---:|
| Maximum | 49 / 62 | 4 / 12 | 7.05 / 8.34% |
| 95th percentile | 97 / 92 | 30 / 36 | 12.29 / 11.49% |
| 90th percentile | 124 / 115 | 73 / 72 | 13.98 / 12.86% |

Lowering the cutoff recovered real damage at a substantial cost. Even before thresholding, the strongest point fell outside the damage in more than half of the defective photos. The network needs better information about which part it is looking at. A useful next test would compare patches within learned component identities, especially for loose objects whose position varies widely.

## Reproduction

Run in the project environment from the repository root. The fusion command retrains the earlier surface networks. The other two commands read only the images and require no pretrained model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in fusion common limits
do
    python -m normal_parts.shared_dense_"$study" "${roots[@]}" > "$study.txt"
    diff -u "shared_dense_$study.txt" "$study.txt"
done
```

All 20 real single-signal control rows matched the previous nearby study. The 20 maximum-cutoff color and shared control rows matched the other two reports. The benchmark informed development, so testing with a product excluded from training still leaves the need for a blind evaluation.
