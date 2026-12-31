# Learning where a missing divider should have been

The weakest remaining logical pushpin outline in the baseline was photograph 064. The grid detector correctly identified the missing partition, but only 308 of its 896 highlighted pixels intersected the 902 annotated pixels. Mean brightness across a whole row or column can locate a visible wall. A missing section gives that calculation little evidence about its own position. An offset of several pixels consumes most of the width of the predicted strip.

## Using the rest of the tray

The [review](divider_motion.py) reuses the live grid detector to discover repeated boundaries and to flag gaps. It samples full-resolution profiles at each discovered interface. On each of the 372 healthy training photographs, the models use visible separators to predict hidden ones. The grid supplied 22 interfaces. There are four estimates.

* The median healthy brightness profile provides a fixed reference.
* A regularized linear model estimates the missing centers from the centers still visible.
* A neural network predicts center displacements after random subsets of the interfaces have been hidden.
* The [earlier context network](SITE_DIVIDER_CONTEXT.md) reconstructs the complete brightness profiles directly.

The two center models shift each section of the reference profile independently. A nonnegative least-squares fit learns the relative weights of the four estimates on 35 healthy validation images, hiding one interface at a time. We normalize weights to sum to one. The other 34 validation images evaluate reconstruction. The grid detector still uses all 69 validation photographs to calibrate its original alarm.

| Mean squared profile error on 34 trays | Seed 42 | Seed 7 |
|---|---:|---:|
| Fixed reference | 0.05051 | 0.05051 |
| Linear displacement | 0.02207 | 0.02207 |
| Neural displacement | 0.02207 | 0.02200 |
| Direct reconstruction | 0.02141 | 0.01754 |
| Learned combination | **0.01667** | **0.01573** |
| Combination from another tray | 0.07334 | 0.07242 |

The last row shifts the combined predictions by one photograph. Its larger error supports the interpretation that the model uses spatial information specific to the current tray.

## Test outlines

Only pushpins passed the grid screen among the five collections. The [isolated check](divider_motion_check.py) refit the grid and verified exact mask identity between the original grid prediction and the missing strips on 13 photographs at both seeds. The original prediction counts matched the final baseline counts for all 13. The live review requires pixel identity with the actual incoming mask and leaves mixed or empty warnings unchanged.

| Method on the 13 photographs | Mean Dice 42 | Mean Dice 7 | Pooled Dice 42 | Pooled Dice 7 |
|---|---:|---:|---:|---:|
| Original grid | 68.91% | 68.91% | 68.18% | 68.18% |
| Fixed reference | 69.88% | 69.88% | 71.79% | 71.79% |
| Linear displacement | **84.15%** | **84.15%** | 83.76% | 83.76% |
| Neural displacement | 83.37% | 82.05% | 83.17% | 82.36% |
| Direct reconstruction | 80.49% | 83.49% | 80.73% | 83.63% |
| Learned combination | 83.67% | 83.43% | **83.82%** | **83.85%** |

On 064, Dice rose from 34.26% to 81.10% and 80.10%. The combination lost accuracy on 067 at seed 42 and on 063, 066 and 067 at seed 7. We retained the combination for the full experiment because it minimized healthy reconstruction error and performed well on the primary pooled measure. The linear result limits the evidence for an added benefit from neural reasoning.

Substitution into the baseline replay projects mean logical Dice over all 91 pushpin defects from 87.06% to 89.17% and from 87.41% to 89.49%. Pooled logical Dice projects from 94.16% to 94.28% and from 94.23% to 94.35%. These are retrospective estimates. Later stages could produce different masks of equal area. Full integration is still being verified. The regular lattice assumption, original brightness test and profile outline threshold remain engineered.

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md). The first command repeats the isolated measurements. The second runs the [combined inspector](composition_review.py) with the two [material reviews](MATERIAL_PAIR.md) and the divider model in the same aligned camera frame.

```bash
python -B -m divider_motion_check "${roots[@]}"
python -B -m composition_review 42 "${roots[3]}" "${roots[1]}" "${roots[0]}" "${roots[2]}" "${roots[4]}"
```

The [recorded output](divider_motion_results.txt) lists the weights in the four estimate order above, validation errors in the first table order, and pixel triples in the second table order. Each triple contains annotated, correctly highlighted and predicted pixel counts.
