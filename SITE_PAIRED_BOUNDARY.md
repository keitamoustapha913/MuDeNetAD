# Separating touching shapes inside a large edge warning

After the [color comparison](SITE_COLOR_CHOICE.md), screw bag 068 had the largest structural pixel error in the first run and the second largest in the other. The convex outline around unexplained edges included neighboring material and background between two touching pieces.

## Learning the outer boundary

The optional `--paired-boundary` check learns a typical outer edge from the strongest brightness drop in the median radial profile of healthy compact parts. This gave a radius of 23 pixels in both runs. The network learns to find this edge in the average absolute radial gradient after simulated resizing, contrast changes and noise. The input has one value per radius. The training target is the scaled location of the learned drop.

Only large, unchanged edge warnings qualify. Gradient votes locate two possible centers inside the warning. We require comparable votes, similar predicted radii, touching disks with separate centers and at least two thirds of the proposed area inside the original warning. The disk approximation, checks and scale range are engineered. Both runs located centers at (301, 318) and (284, 275). The learned radii were 29 and 28 pixels at seed 42, then 28 and 27 at seed 7.

## Controls

We resampled the 240 healthy validation profiles per seed along their radial dimension using linear interpolation with replicated borders. The reference is 23 times the scale, a proxy for the expected radius. The baseline uses the largest average absolute gradient over the same search range.

| Scale | Gradient mean absolute error in pixels, 42 / 7 | Network error, 42 / 7 |
|---|---:|---:|
| 0.85 | 0.54 / 0.54 | 0.64 / 0.59 |
| 1.00 | 0.81 / 0.82 | 0.44 / 0.48 |
| 1.25 | 4.67 / 4.66 | 0.69 / 0.67 |
| 1.40 | 5.50 / 5.60 | 1.57 / 1.23 |

## Paired replay

Refitting from the cached training centers reproduced every network weight for both seeds. We replayed 341 upstream predictions per seed. Only structural photo 068 changed. Fixed radii of 23 left the disks just short of touching and preserved the original warning. The strongest-gradient control returned radii of 23 and 28.

| Screw bag method | Structural Dice, 42 / 7 | Mean per damaged photo, 42 / 7 |
|---|---:|---:|
| Incoming | 81.344 / 82.387% | 73.902 / 73.961% |
| Gradient | 81.962 / 82.554% | 74.100 / 74.019% |
| Network | 82.181 / 82.733% | 74.175 / 74.083% |

The first run removed a net 2,306 false pixels and recovered a net 464 correct pixels. The second removed 1,986 false pixels but lost a net 539 correct pixels. Both runs improved Dice. Neither recovered a missed photo. The benchmark guided this experiment and the real gain rests on one photo. Independent evaluation is still needed.

See the [pixel counts and reproduction command](SITE_INVENTORY_TOTALS.md).
