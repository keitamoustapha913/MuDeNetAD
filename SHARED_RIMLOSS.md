# Finding exposed background in an intact product's footprint

After the [oversized object experiment](SHARED_OUTSIZE.md) the shared inspector overlapped only 17 of 82 damaged screw bags. Removing broad regional alarms made many predictions more precise but left some tears with no signal. A tear can reveal the same backdrop seen outside the product. A detector looking for unfamiliar colors has little reason to flag that color.

## What a normal image teaches us

We apply the same procedure to every collection. It receives no product identity or coordinates. It uses the first 96 intact training photographs per collection at a long edge of 640 pixels. We estimate the backdrop from the four corners, each one fortieth of the shorter image dimension. Across photographs we take the median corner color and the median of each photo's 99th percentile color distance, expressed as root mean square channel error. A spread above 20 disables the check, as on the textured connector background.

For each photo we take the absolute channel differences from the estimated color, convert to grayscale and average over three by three pixels. A value within the rounded spread, with a minimum tolerance of three, counts as visible background. The footprint consists of locations where background never appeared during training. This definition can include a one-pixel transition along the visible border.

A harmless shift can expose a long, thin strip inside this footprint. We measure the radius of the largest disk fitting in such a patch across all healthy validation photos, with a floor of three pixels. Call that limit R. We retain a connected region if it contains a pixel satisfying both conditions.

* The distance to the edge of the exposed patch exceeds R.
* The distance into the footprint exceeds 3R or the distance to the patch edge exceeds 2R.

The expanded prediction extends the retained patch by roughly R pixels, clipped to the learned footprint. This accounts for a damaged transition around an opening. We combine it with the previous inspector by keeping pixels flagged by either. The footprint, backdrop and tolerance come from intact images. The distance rules and expansion are engineered. No additional neural weights are trained by this check.

## How much does shift rejection matter?

The standalone audit on screw bags measured 122 healthy, 137 logically defective and 82 physically damaged photos. These numbers exclude every earlier detector.

| Check | Healthy alarms | Logical photos marked | Damaged photos marked | Damaged photos with overlap | Correct damage pixels / marked pixels on damaged photos |
|---|---:|---:|---:|---:|---:|
| Any newly visible background | 56 | 82 | 66 | 15 | 13,366 / 69,253 |
| Pixels thicker than R | 1 | 9 | 22 | 14 | 5,388 / 6,180 |
| Connected patches passing both tests | 0 | 0 | 12 | 12 | 12,543 / 12,888 |
| Expanded patches | 0 | 0 | 12 | 12 | 17,864 / 19,289 |

Expansion recovered 5,321 additional defective pixels and included 1,080 additional pixels outside the annotation. The stricter rule also gave up two damage overlaps compared with thickness alone. These are development results. Inspection of benchmark failures informed the design.

## Effect on the shared inspector

Pairs show [seed 42](shared_rimloss_42.txt) and [seed 7](shared_rimloss_7.txt). Each run used the same 1,568 test photos.

| Screw bag measurement | Previous | Patch | Expanded |
|---|---:|---:|---:|
| Pooled structural Dice | 35.757 / 35.245% | 46.345 / 45.900% | 50.186 / 49.767% |
| Mean structural Dice per damaged photo | 14.744 / 14.366% | 23.232 / 22.855% | 25.758 / 25.381% |
| Damaged photos with any overlap | 17 / 17 | 29 / 29 | 29 / 29 |
| Pooled combined Dice | 91.382 / 90.456% | 91.473 / 90.549% | 91.506 / 90.583% |

Both runs still missed 53 of the 82 damaged bags. Logical scores on bags stayed unchanged. With the expansion, bottle logical overlap counts increased from 67 / 73 to 68 / 74, and breakfast-box structural overlap counts increased from 16 / 13 to 17 / 14. Breakfast-box structural Dice remains low at 6.415 / 5.630%. Pushpins and connectors stayed unchanged. Healthy alarm counts stayed at 23 and 26 across the five products. Both repeat evaluations matched their respective archives at the reported precision. This method needs stable framing and a visible uniform background. It cannot explain most damage that leaves the product surface in place.

## Reproduction

Run from the repository root with the five dataset paths in the order shown. Use the same environment as the previous experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_rimloss_audit "$SCREW_BAG"
for seed in 42 7
do
  python -B -m normal_parts.shared_rimloss_report verify "$seed" \
    "$JUICE_BOTTLE" "$BREAKFAST_BOX" "$SCREW_BAG" "$PUSHPINS" "$SPLICING_CONNECTORS"
done
```

The audit prints group, method, photos marked, photos with overlap, predicted pixels and correctly predicted pixels. The full report refits the previous inspector for each collection, checks its pooled metrics and counts against the previous archive, and measures both new masks on the same images. Ground truth enters only after prediction. Each line contains seed, collection, method, R (zero for abstention), logical Dice and overlap count, structural Dice and overlap count, combined Dice, healthy alarms and the two mean Dice scores over individual defective photos. Verification compares the printed report at three decimal places.
