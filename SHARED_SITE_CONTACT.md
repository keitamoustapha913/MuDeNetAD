# Separating a foreign object from a healthy neighbor

Four of the largest outline errors after the [direction study](SHARED_SITE_DIRECTION.md) involved a yellow foreign object touching a healthy pin. On trays 047, 048, 049 and 055, the earlier detector found much of the foreign object but also highlighted the pin. The [surplus check](SHARED_SITE_SHUFFLE.md) could not separate them because the two objects formed a single colored region. Each photo still had the usual 15 regions.

## Training with healthy examples

Imagine cutting two shapes out of a photograph and placing them next to each other. Sometimes both shapes are intact. Other times we spread the material of one shape evenly along its length. Its width comes from its area divided by the number of occupied columns. This changes its outline while approximately preserving its area.

We rotate both shapes independently and move them toward each other. The network sees their combined silhouette. It learns to mark only the visible pixels of the altered shape. Intact pairs have empty target masks. We used the same 1,440 aligned healthy silhouettes as the earlier study and no annotated defects for training.

The network is a small convolutional model trained with foreground pixel loss. We compare it with and without batch normalization. A simpler control tries rotations of the average healthy shape every five degrees, rewards overlap with the region, penalizes a filled outer border and removes the best match.

## When should we replace an earlier warning?

Only pushpins passed the consistent count screen across the five products. Healthy components occupied 132 to 188 pixels in the half-resolution color map. We compared four decisions.

- The unrestricted version checks every region larger than the largest healthy object.
- The count check also requires the usual number of separate regions. This protects warnings about extra intact objects.
- The size check additionally requires at least half the minimum healthy area in predicted pixels, accounting for the resolution change.
- The pair check requires the usual count and a region at least as large as two minimum-sized healthy bodies. It uses the size of the input region before segmentation. This can miss heavily overlapping objects.

All versions retain the earlier mask when no replacement qualifies. A replacement discards the entire earlier warning, which risks hiding a second defect.

## Comparing the decisions

The normalized network sometimes marked just a small fragment of two real pins. For example, on logical photo 003 in seed 7 it would replace 1,652 highlighted pixels with 28. Checking just the output size had another failure. It replaced a useful warning on damaged photo 066 with 268 pixels that entirely missed the damage.

We therefore tested requiring both the pair and output size checks. We also let the network decide whether the photo qualified and used the template to draw the final outline. With multiple joined regions this decision applies to the whole photo, so one confident region can admit another.

The table reports pooled Dice in percent for seeds 42 and 7. The first three comparisons below the baseline use the pair check alone.

| Method | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous prediction | 85.166 / 85.016 | 67.916 / 64.282 | 84.933 / 84.720 | 59.300 / 58.847 |
| Plain network | 85.166 / 84.988 | 69.380 / 61.709 | 84.966 / 84.683 | 59.790 / 56.130 |
| Normalized network | 85.166 / 84.988 | 69.835 / 66.564 | 84.972 / 84.739 | 60.003 / 59.938 |
| Template | 85.154 / 85.004 | 70.818 / 66.818 | 84.971 / 84.758 | 60.497 / 60.040 |
| Normalized network with both checks | 85.166 / 85.016 | 69.835 / 66.564 | 84.972 / 84.767 | 60.003 / 59.938 |
| Network decision with template outline | 85.166 / 85.016 | **70.818 / 66.818** | **84.982 / 84.769** | **60.497 / 60.040** |

Only the four damaged trays identified above changed in the last comparison. The replacement removed 2,882 / 2,835 incorrect pixels and lost 125 / 111 correct ones on damaged trays. It retained 71 of 81 structural hits, 78 of 91 logical hits and 7 / 2 healthy alarms. The simpler template achieved the same structural result but slightly lower logical Dice. The network's contribution here was deciding when to preserve the original warning.

This remains a hybrid experiment. We selected the synthetic edits and size checks after inspecting benchmark errors. The approach has only been tested on one qualifying product, misses ten damaged trays per run and remains below 85% structural Dice. The shared five-product inspector is unchanged.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_contact_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_contact_results.txt) uses the [shape study score columns](SHARED_SITE_SOLIDITY.md#reproduction). Areas are minimum and maximum healthy pixel counts at half resolution. Changed rows list the photo class, file stem, earlier and replacement pixel counts and correct replacement pixels for the final method. Two runs using independently regenerated direction predictions produced byte-identical reports.
