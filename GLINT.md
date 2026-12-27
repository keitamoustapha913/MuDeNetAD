# Does learning the surrounding pattern remove the need for a surface check?

The [reflection detector](LUSTER.md) uses a network to classify a short brightness profile. It also checks the continuity of the reflection and rejects high-contrast surfaces using manually chosen rules. I tested whether a network could learn enough from nine parallel profiles to replace both checks.

## Experiment

Each patch contains nine rows of 13 samples aligned with the candidate reflection. The network sees color averages, color variation and brightness relative to each row's mean. It distinguishes patches around normal brightness peaks from random patches with artificial highlights of varying slope, curvature, width and strength. We sum the positive evidence over a moving window and take the largest response. Each scoring method has its own cutoff from normal validation photos. A pair of independently initialized networks can either average the evidence or require agreement by taking the smaller positive score at each location. We reuse the previous color outline. This experiment runs in place of the previous reflection stage, after earlier stages have left the mask empty.

## Does context matter?

We applied artificial highlights to 3,968 random patches in 62 normal breakfast-box validation images. In one control only the center row changed. In another we shuffled the eight surrounding rows of the full simulation. The table counts positive individual patch scores, before window aggregation and calibration.

| Start | Original | Center row only | Shuffled surrounding rows | Full simulated reflection | Full score higher than center-only score |
|---|---:|---:|---:|---:|---:|
| 42 | 2,573 | 944 | 2,882 | 3,635 | 3,947 |
| 7 | 2,503 | 950 | 2,917 | 3,575 | 3,940 |
| 13 | 2,395 | 887 | 2,795 | 3,590 | 3,948 |
| 31 | 2,425 | 997 | 3,034 | 3,665 | 3,950 |

Changing the surrounding rows while holding the middle row fixed affects the network. The high original counts also show a weakness. The training negatives come from detected peaks, whereas the simulated positives and these controls start at random locations. Random unmodified patches can score highly. These are dependent patch trials, not image-level false-alarm rates.

## Five-product replay

| Fresh screw-bag comparison | Structural Dice | Complete physical misses | Good photos with alarms |
|---|---:|---:|---:|
| Previous reflection detector, starts 42 and 7 | 86.778% | 54 | 12 |
| Nine rows, mean | 85.275% | 55 | 24 |
| Nine rows, agreement | 85.446% | 54 | 22 |
| Agreement with previous contrast check | 86.781% | 54 | 12 |
| Previous reflection detector, starts 13 and 31 | 86.771% | 54 | 12 |
| Nine rows, mean | 83.964% | 52 | 34 |
| Nine rows, agreement | 84.190% | 53 | 33 |
| Agreement with previous contrast check | 86.452% | 54 | 15 |

The first pair with agreement triggered six extra alarms on good pushpin trays. Pooled structural Dice on that category fell from 85.226% to 52.324%. A continuous highlight may be normal for a particular material. Learning continuity alone was insufficient, so this experiment is excluded from the main inspector.

## Reproduction

The first command reads the saved results. The remaining commands repeat the controls and regenerate the proposals.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.glint_results
python -m unittest tests.test_glint
python -m normal_parts.glint_controls .artifacts/cross/breakfast_box
out=$(mktemp -d)
python -m normal_parts.glint_check "$out" .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors ~/Downloads/juice_bottle .artifacts/five/pushpins .artifacts/cross/screw_bag
python -m normal_parts.glint_results "$out"
```
