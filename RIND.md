# Does a patch belong with its surroundings?

Most physical misses are still on breakfast boxes. Several marks on fruit looked ordinary in isolation. For example, a small dark area can be a stem or a puncture. A previous [surface model](RUPTURE.md) practiced on simulated damage. Here the network learns from ordinary parts of good photos by asking which details fit together.

## Training exercise

The existing [material discovery step](BLEMISH.md) selects the smoothest recurring compartment. We sample 512 locations per normal training photo. At each location we measure average color, color variation, fine detail and edge direction consistency in squares 7, 21 and 49 pixels wide. We read the surroundings from the original photo so the compartment crop cannot create a false edge.

Each batch contains 512 genuine examples. A shuffled copy exchanges the measurements for the two smaller squares together while keeping the widest square fixed. A neural network with two hidden layers learns to recognize the shuffled examples. The network sees no defect masks, fruit names or manually supplied locations. Training runs for 1,500 batches. Run A averages starts 42 and 7, and B averages 13 and 31. Both use the same sampled training locations.

At inspection time we take the strongest positive response within the discovered region and follow its connected positive neighbors. We project this region from the four-pixel sampling grid and expand it by four pixels. We require the peak to exceed 1.5 times the highest peak on 62 good validation images. Earlier predictions take priority.

## What changed?

| Comparison | Mean structural Dice on boxes A / B | Complete misses A / B |
|---|---:|---:|
| Previous detector | 47.02% / 44.25% | 32 / 34 |
| Shuffle only the smallest square | 47.02% / 44.25% | 32 / 34 |
| Shuffle both smaller squares | 48.86% / 46.09% | 30 / 32 |

| Photo | Marked pixels | Predicted pixels A / B | Overlap A / B | Dice A / B |
|---|---:|---:|---:|---:|
| 045 | 584 | 908 / 908 | 584 / 584 | 78.28% / 78.28% |
| 054 | 772 | 767 / 799 | 674 / 687 | 87.59% / 87.46% |

The two photos were the only changed predictions. Fresh fits through the direct prediction method reproduced both sets of overlap and area counts. Using twice the normal maximum recovered only 045. Averaging the scores across a three-by-three neighborhood introduced a false alarm in A. Summing positive scores over each connected region also flagged 016 in A, covering just 101 of its 8,149 marked pixels. Without expansion the two-scale model reached 48.75% and 46.01% mean structural Dice. Eight pixels of expansion gave 48.53% and 45.75%.

Only breakfast boxes qualified under the earlier material selection. The five-product audit reused existing predictions elsewhere. The network learns local compatibility. The choice of features, scales, selection rule and outline remain engineered. The benchmark informed these choices and two recoveries do not establish blind generalization.

## Reproduce

Run from the repository root in the vision environment. The first commands reuse saved counts. The last two rebuild them for both training tasks.

```bash
python -m normal_parts.rind_results
python -m normal_parts.five_product_audit
python -m unittest tests.test_rind
out=$(mktemp -d)
python -m normal_parts.rind_check .artifacts/cross/breakfast_box "$out"
python -m normal_parts.rind_results "$out"
```
