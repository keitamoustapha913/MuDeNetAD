# Separating cuts from natural creases

A healthy piece of fruit can have a crease that looks like a cut. Sorting the training crops consistently helped the network find more damage, but it also flagged ordinary creases and a fruit boundary. A second network now checks the texture of each warning. A separate shape check retains rounder marks.

## Removing a source of variation

In the [order study](SHARED_FISSURE_ORDER.md), exchanging the labels of two otherwise identical groups changed which artificial cut each crop received. We now sort the 288 training crops by their pixel bytes before the [cut network](SHARED_FISSURE.md) samples them. A second training pass processes groups by size, using pixel content to break ties. This makes both steps independent of the arbitrary group names when membership and within-group order stay fixed.

The two seeds still initialize different weights and generate different edits. Neither sorting nor the new checks guarantee consistent results across runs.

## How a warning earns an outline

1. The cut network must give a stronger warning than it produced on any healthy crop. The difference from the group's usual response at that position must also exceed the healthy maximum.
2. We measure the brightness and color differences between a candidate area and four blurred versions of the crop. A small network learns from ordinary warnings on healthy training and validation crops and from fresh simulated cuts on healthy training crops. Only 10 / 11 ordinary warnings and 264 / 265 simulated examples qualified. The network must score the area above all ordinary training examples.
3. Some round marks have little texture. The detector also accepts a candidate if its ratio of short to long axis variance exceeds the 75th percentile of the healthy warnings. It ignores regions smaller than eight pixels in the normalized crop.

A warning must pass step 1 and either step 2 or step 3. Only photos with no prediction before the cut stage qualify. The current model replaces the earlier narrow cut check. Its healthy validation images contribute to fitting the second network, so they cannot measure generalization.

## Real breakfast boxes

Each pair gives seeds 42 and 7. We use 90 physically damaged boxes and 102 healthy boxes.

| Method | Damaged boxes reached | Healthy alarms | Mean structural Dice |
|---|---:|---:|---:|
| Before cut checks | 75 / 71 | 1 / 3 | 62.490 / 59.201% |
| Earlier cut network | 76 / 72 | 1 / 3 | 63.333 / 59.952% |
| Sorted crops only | 78 / 73 | 4 / 5 | 64.599 / 60.525% |
| Sorted plus texture | 77 / 72 | 1 / 3 | 64.117 / 60.029% |
| Sorted plus shape | 77 / 72 | 1 / 3 | 63.775 / 59.697% |
| **Sorted plus both checks** | **78 / 73** | **1 / 3** | **64.599 / 60.525%** |

| Photo | Earlier Dice | New Dice | What changed |
|---|---:|---:|---|
| 054 | 0 / 0% | 72.24 / 0% | Both checks accepted the first run's warning. The second run missed it. |
| 055 | 75.84 / 0% | 43.38 / 44.62% | The shape check retained this mark in both runs. The first outline lost 252 correct pixels. |
| 074 | 0 / 67.61% | 74.22 / 74.51% | The texture network kept this narrow mark in both runs. |

No other box mask changed from the earlier cut inspector. The inspector still misses 12 / 17 damaged boxes. Pooled structural Dice rose to 88.554 / 88.085%. We inspected test failures and tried several feature and threshold choices. This is retrospective evidence from one product, with just three affected photos. The shape rule and the synthetic damage generator remain hand-designed.

## Checks on additional healthy crops

The other 255 healthy training photos supplied 763 crops excluded from fitting this stage. We reused the [earlier simulation protocol](SHARED_FISSURE_ORDER.md#held-out-simulation) and the same edits.

| Method | Clean crop alarms | Simulated cuts reached | Mean edited Dice |
|---|---:|---:|---:|
| Sorted only | 2 / 3 | 650 / 674 | 64.377 / 66.937% |
| Texture | 2 / 1 | 645 / 669 | 63.869 / 66.503% |
| Shape | 0 / 2 | 40 / 98 | 4.079 / 9.986% |
| Both | 2 / 2 | 645 / 670 | 63.869 / 66.601% |

Filtering sacrificed five and four simulated detections. No added healthy alarms on the real test boxes does not mean that all healthy crops pass inspection.

## Reproduction

The [first report](shared_cut_texture_42.txt) and [second report](shared_cut_texture_7.txt) use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). [Simulation rows](shared_cut_texture_challenge.txt) give seed, challenge, method, crop count, clean alarms, simulated hits and mean Dice.

We checked all 550 box masks against a separate replay using saved responses. Reversing the group order left the sorted training inputs identical. Refitting the second network with the reversed groups and the saved first network also reproduced every test mask.

We trained from the original healthy photos and used saved predictions from the [landmark filter](SHARED_LANDMARK_FILTER.md). Only breakfast boxes qualified after checking all five products. The other four scores were carried forward. To rebuild eligible prior predictions too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_cut_texture_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    2>"$tmp/$seed.log" | diff -u "shared_cut_texture_${seed}.txt" -
done
grep -h ' challenge ' "$tmp/42.log" "$tmp/7.log" | diff -u shared_cut_texture_challenge.txt -
```
