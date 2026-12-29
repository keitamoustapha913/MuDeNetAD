# Learning the boundary of an extra object

After [sector completion](SITE_SECTOR_COMPLETION.md), the largest remaining screw-bag pixel error came from photo 068. The foreground detector found the brighter regions of two touching objects. Much of the material between those regions fell below the detector's confidence threshold.

## Training with healthy photographs

The [insertion experiment](normal_parts/site_insert_boundary.py) takes an automatically detected compact part from a healthy photo and pastes it onto a random healthy crop. The approximate radius comes from the brightness profile of the learned template. Random polygons, rotations, brightness changes, blur and unequal horizontal and vertical scales change the appearance. Each of the 384 crops contains one or two insertions. The masks describe the synthetic edits and can include background around the real part.

A small convolutional network takes nine brightness and texture measurements at each half-resolution location. Dilated convolutions let it see surrounding material. It learns to predict the pasted pixels over 250 optimization steps. It sees no real defective photos or annotations during fitting.

## Applying the new outline

We recompute the [unexplained foreground](SITE_RESIDUE_REVIEW.md) after masking the expected components. A local warning within the normal template budget must have the same area as the full-resolution unexplained foreground. Equal area is only a proxy for matching the incoming mask.

The existing classifier measures foreground appearance. The new network estimates whether a patch resembles an insertion. We compare three masks using the original foreground score above 0.5, the insertion score above 0.1 and the product of the scores above 0.025. Each excludes pixels within eight working-image pixels of the known components. We keep the connected region with the largest overlap with the original foreground, close small gaps and remove thin projections. We keep the original warning if the proposed mask is empty. Only screw bags have the required fitted inventory on these five collections.

## Results

Pairs show seeds 42 and 7. Mean structural Dice gives equal weight to all 82 damaged bags.

| Outline | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|
| Incoming | 83.592 / 83.187 | 76.898 / 76.518 |
| Existing foreground classifier | 83.699 / 83.884 | 76.903 / 76.934 |
| Insertion network | 84.176 / 84.032 | 77.260 / 77.031 |
| Both scores | 84.165 / 84.187 | 77.230 / 77.154 |

The combined method had the higher lower-seed score. The insertion network alone was slightly better on seed 42. Four photos changed in the combined comparison, all improving in both runs.

| Damaged bag | Incoming Dice (%) | Combined outline Dice (%) |
|---|---:|---:|
| 059 | 84.0 / 60.9 | 86.4 / 87.4 |
| 065 | 81.8 / 83.9 | 85.1 / 86.1 |
| 066 | 66.4 / 65.3 | 76.6 / 69.7 |
| 068 | 73.8 / 63.6 | 85.0 / 82.7 |

No logical or healthy rows changed. Both runs still missed 014 and 036. Neither run passed the 85% structural target.

## Reproduction and limits

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --insert-boundary
```

The comparison reused previous fitted models and predictions and trained the insertion network separately for both seeds. We checked class membership and ground-truth pixel counts against independent references for all four variants across 1,568 photos per seed. The two runs share the same photos. We explored thresholds and cleanup settings after inspecting development errors. The experiment demonstrates a retrospective improvement on four photos and leaves transfer to new products untested.
