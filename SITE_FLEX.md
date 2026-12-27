# Learning which side of a break has bent

The [previous model](SITE_SHEAR.md) allowed a longer outline only when part of the opening was as bright as a healthy rim. A network can learn this decision from examples of straight and bent edges. We removed the brightness check and the requirement to grow the outline one connected angle at a time.

Starting at each end of a detected break, we walk away from the opening. One small neural network looks at the first eight brightness profiles and predicts whether that side has bent. A second sees 32 profiles and predicts which angles have shifted. It trains only on displaced examples. Both networks must agree before we add an angle. They learn from simulated changes to normal parts with random directions, lengths and small errors in the position of the opening.

This replaces the previous bend review on empty masks after the [surface review](SITE_QUORUM.md). It retains the [short break detector](SITE_NOTCH.md), including the angular sampling, contrast vote and radial limits. Only screw bags qualified among the five products. The view sizes, simulation and choice of training range reflect retrospective experiments. The test photographs informed these choices.

## A check using healthy validation parts

We sampled 1,024 unbent and 1,024 bent views per condition from the same 60 healthy validation bags. These are repeated views, not independent products. The training displacement was 6 to 11 radial samples. The mild condition below uses smaller shifts. Scores measure overlap of displaced angles in simulated views, excluding the gap detector and image projection.

| Simulation | Detected bends out of 1,024 | False extensions out of 1,024 | Angular Dice |
|---|---:|---:|---:|
| Training range | 1,011–1,017 | 4–12 | 97.14–97.29% |
| Mild, 2 to 6 samples | 554–658 | 2–11 | 69.36–76.50% |

Ranges cover eight training seeds. Extending every accepted side by all 32 angles can achieve at most 88.05% on the stronger simulation. Even granting perfect coverage of all 25,571 shifted angles, that rule predicts at least 32 times the number of accepted sides. The learned length is useful when bend length varies.

## What changed on real photographs?

Each pair shows pixel Dice in percent for seeds 42 and 7.

| Method | Damaged bag 016 | Damaged bag 038 |
|---|---:|---:|
| Previous brightness check | 52.42 / 53.71 | 74.21 / 74.21 |
| Length network alone | 54.13 / 49.89 | 38.64 / 41.13 |
| Side network with fixed 32-angle extension | 71.75 / 72.41 | 74.21 / 74.21 |
| Both networks | 56.15 / 53.71 | 74.21 / 74.21 |

The fixed extension covers more of the larger real bend. We kept the learned length because of its stronger performance on variable simulated lengths and the goal of learning the outline. Six additional training starts for the two networks gave 53.71–55.26% on 016 and 74.21% on 038, reusing the two original gap models. With both networks, only 016 in the first run changed relative to the brightness check. It covered 235 of 531 marked pixels, up from 211.

An exploratory training range of 2 to 11 samples detected 903–982 mild synthetic bends. It overextended the smaller real break in all eight starts. This exploratory comparison used the same simulation with the lower training bound changed to 2. The archive covers the retained training range. Two real cases are insufficient to establish generalization.

## Reproduction

Pass the five product paths in the roots array. The first command fits the new models and checks the simulated and real counts. The second replays the alternatives over earlier archived counts and checks the source annotations.

```bash
python -m normal_parts.site_flex_check "${roots[@]}"
python -m normal_parts.site_flex_results "${roots[@]}"
python -m unittest tests.test_site_flex
```
