# Where does the thread stop?

A neighboring object can extend the apparent outline of a short screw. We investigated bags 094 and 098 because both runs failed to overlap either annotated region. Looking for the end of the repeating thread gives another way to estimate where the screw stops.

The optional inspector follows the missing-part check and precedes the learned pair check. Only screw bags qualified. The median spectrum along healthy candidate axes gave a repeat distance of 4.41 pixels. We search 25 angles and 29 sideways offsets for a strong repeating pattern. At each distance from the peak we keep the stronger side and measure its change from the peak. Reversing the axis leaves these features unchanged.

A small neural network distinguishes normal profiles from copies compressed by factors of 1.5 to 3. Each model must exceed its own maximum healthy score from training and validation. The two runs share this vote. A learned endpoint model aligns the outline and a learned pairing model predicts the expected length from the other part.

For incoming masks smaller than one estimated part width squared, we draw the missing extension. For masks larger than the width times the sum of the two lengths, we draw both possible extensions if both candidates also score above zero in both models. Otherwise we preserve the earlier decision. This second rule reduces a nearly whole-bag prediction on bag 108. Window sizes, area rules and projected geometry remain engineered. The test cases informed these choices.

| Screw bag logical result, seeds 42 / 7 | Photos with overlap out of 137 | Mean Dice per photo | Pooled Dice |
|---|---:|---:|---:|
| Previous | 135 / 134 | 85.93 / 84.02% | 91.85 / 90.72% |
| Fill only empty masks | 136 / 136 | 86.93 / 85.29% | 91.87 / 90.73% |
| Include tiny masks, use raw peak | 137 / 136 | 87.23 / 85.01% | 91.87 / 90.72% |
| Align to endpoint | 137 / 136 | 87.51 / 85.29% | 91.87 / 90.73% |
| Replace every joint alarm with one extension | 137 / 136 | 87.14 / 84.70% | 92.77 / 91.60% |
| Include paired correction for broad masks | 137 / 136 | 88.14 / 85.89% | 92.83 / 91.66% |

Allowing one model to decide caused one healthy alarm at seed 42. The paired correction kept all 575 healthy photos clear. Structural counts and the other four products were unchanged. A fresh fit reproduced the archive byte for byte. The replay uses saved earlier counts. These [five-product results](FIVE_PRODUCT_PROGRESS.md) measure retrospective development performance.

## Reproduce in the vision environment

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.pose_period "${roots[@]}" | cmp - normal_parts_pose_period_results.json
python -B -m normal_parts.pose_period_results "${roots[@]}"
```
