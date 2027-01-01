# Learning how a healthy component faces

The [placement network](SHARED_PLACEMENTS.md) found the label at its expected location even when it was turned sideways. The fruit icon and background are still familiar in these photographs. Their orientation supplies the missing evidence.

## Training without defect labels

Only the bottle collection qualified. The detector first requires exactly one learned component containing the center of the smaller predictive region. It aligns healthy examples within each discovered appearance group and updates a median template three times. It uses the first 96 healthy training images to fit the templates and the network.

Each aligned example generates eight training views at 45-degree intervals. We mask the corners to prevent the classifier from reading the black triangles introduced by rotation. A small convolutional network learns to predict the angle from the remaining color and texture. The detector still relies on the earlier discovery procedure, a bounded search for translations, fixed angles and hand-designed decision rules.

## Locating the affected area

At inference we compare each template with the image at all eight angles. A turned match must reduce root mean squared error by more than 20% compared with the best upright match, and its error must stay within the range observed on healthy training and validation images. The network then checks the angle from the observed patch at that location.

The affected area depends on whether turning the component also changes the surrounding pattern. We measure the mean color change in a band around the center of the template. If it exceeds the greatest healthy alignment error in that band, the warning covers both the upright and turned outlines. Otherwise it covers just the smaller predictive region in both orientations. A confident detection replaces the earlier mask, which risks discarding unrelated simultaneous damage.

This is a retrospective experiment. We examined test failures to decide to study rotation and to distinguish central changes from broader changes. The model was fitted only on healthy photos and their generated rotations.

## Bottle results

Each pair shows seeds 42 and 7. Structural overlap counts any intersection with the annotated damage.

| Check | Structural Dice | Mean structural Dice per damaged photo | Structural overlap out of 94 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 52.317 / 50.088% | 21.142 / 20.793% | 31 / 32 | 81.480 / 80.608% |
| Templates with adaptive extent | 65.679 / 62.816% | 29.003 / 28.202% | 40 / 40 | 82.692 / 81.779% |
| Neural confirmation with whole label | 64.294 / 61.530% | 28.257 / 27.456% | 40 / 40 | 82.477 / 81.570% |
| Neural confirmation with adaptive extent | 65.679 / 62.816% | 29.003 / 28.202% | 40 / 40 | 82.692 / 81.779% |

The network agreed with the angle search on all nine rotations. This comparison shows no incremental benefit from neural confirmation. Restricting the outline for two central changes improved precision. Logical Dice stayed at 84.999 / 84.336%, and each run still raised six alarms on 94 healthy photos.

The nine rotation photos scored 88.5% pooled Dice in both runs. The remaining 54 complete misses per run include every structural photo from 058 through 084. These 27 small defects contain only 22,589 annotated pixels in total. Structural photos 044 through 057 account for 146,544 / 194,459 incorrectly marked or missed pixels, including major changes in liquid appearance. Both error types deserve separate attention.

## Reproduction

The report refits the earlier bottle inspector and checks its pooled metrics and counts. All four other collections decline the check and retain archived scores. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_orientation_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_orientation_42.txt) · [Seed 7 report](shared_orientation_7.txt)
