# A shallow cut on a moving surface

The [coverage audit](SITE_CHROMA_RANK.md#which-missing-defects-can-these-scores-reach) found six missed defects entirely inside moving crops at both seeds. On photo 074 a light band runs alongside a shadow. A simple line contrast measure responded more strongly to many healthy stems and edges. A network trained on dark marks alone had also missed the cut.

## What changed

The [relief check](normal_parts/site_relief.py) fits the same two-mode appearance model on each collection and searches for moving components using the [existing center detector](SITE_INTERIOR.md). Only breakfast boxes supplied eligible crops. The network receives 48 by 48 views of those components and learns to outline a simulated shallow groove. We brighten one side and darken the other. We vary the length, width, orientation, curvature, position and strength of the two bands. A quarter of examples in expectation have no edit. Each fit uses 600 optimization steps of the [curved mark network](normal_parts/site_curved.py).

Some high neural responses were near the edges of crops, where a second piece or the tray can appear. Averaging rotated predictions did not resolve this in exploratory tests. We therefore compared two scores using the same neural predictions.

- **Uniform** takes the maximum of the probability map after three by three averaging.
- **Weighted** multiplies that smoothed map by the square root of the average simulated training mask after Gaussian smoothing with a standard deviation of four cells. This emphasizes locations where the network saw edits. The simulated positions favor the interior by design.

Each score must exceed its own maximum across all unedited training and validation crops. We keep the connected region above 0.5 in the original neural probabilities containing the winning location. Earlier nonempty predictions are preserved. The simulated shapes, smoothing and position weights were developed after looking at test failures. We explored several weighting strengths. These results are retrospective.

## Paired five-product replay

We started from the [learned spatial color outline](SITE_CHROMA_FIELD.md), excluding the separate neighborhood confirmation on bottles. The weighted model changed only damaged breakfast box 074. Uniform scoring missed it at seed 42 and produced the same outline at seed 7.

| Seed | Predicted pixels | Annotated pixels | Overlap | Dice | Box structural misses | Mean box structural Dice |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 542 | 513 | 293 | 55.55% | 11 → 10 | 64.58% → 65.20% |
| 7 | 455 | 513 | 294 | 60.74% | 12 → 11 | 63.11% → 63.79% |

The network found part of one more real cut in both starts. Five of the six fully covered misses remain. The other four products had no eligible moving surface and retained their prior predictions. This result gives no evidence that the new network transfers to other products.

| All five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 91.375% | 91.266% |
| Pooled structural Dice | 88.433% | 87.948% |
| Pooled combined Dice | 91.096% | 90.950% |
| Mean structural Dice | 73.913% | 73.586% |
| Mean combined Dice | 80.013% | 79.713% |
| Structural misses | 17/432 | 17/432 |
| Healthy alarms | 8/575 | 9/575 |

The independent count audit checked all 1,568 photo identities and annotation areas. All 15 pooled targets passed at both seeds even when omitting any one photo. This audit cannot validate the shapes of masks from counts alone.

## Reproduction

Use the environment and roots from the [inventory evaluation](SITE_INVENTORY_TOTALS.md#reproduction).

```bash
python -m normal_parts.site_relief_check "${roots[@]}"
python -m normal_parts.site_inventory_audit --relief "${roots[@]}"
```

The first command refits both variants and reviews empty masks. The second audits the [archived counts](site_relief_counts.csv) alongside the four unchanged products. For a fresh integrated run add `--chroma-field learned --relief` to the inventory command.

## Fresh training verification

Fresh runs at seeds 42 and 7 through `--chroma-field learned --relief` reproduced all 550 breakfast box records, including the photo identifiers and predicted, annotated and overlapping pixel counts. There were 10 and 11 complete structural misses and one and zero healthy alarms, respectively. This check compares counts and excludes the subsequent radial cut experiment.
