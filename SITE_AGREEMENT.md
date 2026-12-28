# Can one network recognize a patch that belongs in a different context?

Imagine finding a label that looks familiar on its own. Would the photos with similar liquid and packaging also have that label? We tested this question without providing product names, component coordinates or examples of real faults to the network.

## How to separate context from unusual appearance

Each healthy training image supplies a 16 by 16 grid of color and texture measurements. At every cell we compare the observation with the same position in all healthy references for that product. We ask which 16 references best match the nearby cells in a five by five window, and which 16 best match everything farther away. Both comparisons exclude the cell being checked.

A small neural network sees how well the patch matches all references, the nearby selection and the distant selection. It learns to give a higher score to a replacement than to the original. We rotate the product left out of network training. Each fit uses healthy validation examples from the other four products and their own healthy training references. The new product still supplies healthy reference photos. This is a transfer test of the scoring network with local references.

We tried two training exercises.

- **Swap** takes the same cell from the preceding healthy validation photo, wrapping around at the beginning. Every original patch appears once as a replacement. A score based only on the patch sees exactly the same collection of values in both groups.
- **Mixed** adds a second exercise that moves a patch from another position in the same photograph. This can change both appearance and context. Each cell is tested separately with the original surroundings. We exchange descriptors so no cut edges reveal the answer.

The synthetic measure is how often the replacement scores higher than the original, giving half credit for ties. A replacement can still be valid. This exercise cannot demonstrate that a real component is incompatible.

## Real localization

On each of the 561 logical test photos, select the highest-scoring 26 of 256 cells. Tied cells share the remaining selection equally. Measure the percentage of marked pixels inside that selection, then average the percentages over photos. A constant score gets 10.16%. This measures recall with a fixed area budget. It does not measure Dice or healthy alarms.

## Reproduction

Set the roots array in order to juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors.

```bash
python -m normal_parts.site_agreement_check "${roots[@]}"
python -m unittest tests.test_site_agreement
```

The columns are raw mean distance to the four closest references, normalized distance, additional normalized distance when restricted to nearby or distant matches, swap training with seeds 42 and 7, and mixed training with seeds 42 and 7. The three real rows use raw scores, scores standardized by healthy validation position, and scores with context reference indices shifted by half the bank. The last control preserves the patch measurements and disrupts their correspondence with selected references.

## Results

The synthetic checks used 305 validation photos and 78,080 cell comparisons per exercise. Pairs of percentages give seeds 42 and 7. Averages weight each photo equally.

| Exercise | Raw distance | Nearby restriction | Swap network | Mixed network |
|---|---:|---:|---:|---:|
| Same-position swap | 49.91 | 75.67 | 78.31 / 78.19 | 77.59 / 77.63 |
| Move within a photo | 88.26 | 67.30 | 73.60 / 66.67 | 94.77 / 94.47 |

Adding moves reduced swap performance slightly but improved real recall in both runs for every product. The table shows the percentage of marked logical pixels covered within the fixed area, using raw scores.

| Product excluded from training | Photos | Raw distance | Swap network | Mixed network |
|---|---:|---:|---:|---:|
| Juice bottle | 142 | 63.02 | 34.10 / 31.76 | 52.99 / 52.93 |
| Breakfast box | 83 | 30.08 | 8.77 / 7.16 | 26.37 / 27.49 |
| Screw bag | 137 | 18.63 | 17.85 / 17.71 | 21.07 / 19.95 |
| Pushpins | 91 | 26.47 | 27.60 / 23.78 | 34.68 / 33.77 |
| Splicing connectors | 108 | 33.53 | 15.33 / 13.13 | 20.47 / 19.61 |
| All photos | 561 | 35.70 | 21.71 / 19.81 | 32.02 / 31.59 |

When we broke reference correspondence, mixed recall fell to 27.38% and 28.26%. In particular, pushpin recall fell to 21.48% and 20.86%. Breaking correspondence helped on connectors and boxes. Standardizing the mixed scores by location gave 30.21% and 30.30% overall.

The shared scorer beat raw distance on bags and trays in both starts. On those collections the context comparison makes a measurable contribution. For the other three products a patch's own appearance was a better guide. A grid can split a component across cells, and the task rewards sensitivity to ordinary changes in lighting and pose. The next comparison should isolate these effects by testing swaps after alignment.

We retained the existing five-product detector. The synthetic training change was motivated by the first real evaluation, so this is a retrospective experiment. The evaluation does not establish blind transfer or automatic component discovery.
