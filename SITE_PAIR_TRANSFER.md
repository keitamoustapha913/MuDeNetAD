# Can other products teach a detector to recognize mixed materials?

After [local material repair](SITE_MATERIAL_REPAIR.md), eight breakfast boxes accounted for 474,966 of 684,026 missed damage pixels in the first run. Photos 075 through 082 had patches of two materials scattered across both compartments. The detector often outlined just the unusual patches. The annotations covered both affected regions.

## Training the relationship classifier

We sampled every sixth healthy training image from each of the four other products. For each collection the [material network](SITE_MATERIAL_CODES.md) assigned unnamed codes to image patches. For source training only, we grouped sites by the most likely code averaged over healthy photos, keeping groups of at least 16 sites. These groups can be disconnected and need not be real components.

For every ordered pair of different groups, we measured the average probability of each group's own code and the other group's code on each side. We simulated reciprocal mixing by blending the two distributions in independently sampled proportions. Negative examples included unchanged pairs, one-way transfers, reduced evidence and full swaps. A network learned to recognize the reciprocal examples from the four probabilities and their differences from the pair's healthy mean.

The transferred classifier trained without breakfast boxes. The detector still learned the target regions and healthy reference from normal boxes. For each ordered pair we required a network probability above 0.8 and above its healthy validation maximum. A positive decision replaces the prediction with the union of the participating regions. This can discard an unrelated warning. Only the breakfast box qualified for regional inventory discovery in this replay.

## What changed on 275 breakfast boxes?

Pairs show seeds 42 and 7. Controls use the same incoming masks.

| Method | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Previous | 86.106 / 82.405% | 56.023 / 46.292% | 79.169 / 74.273% |
| Both partner probabilities above validation maxima | 86.101 / 82.195% | 68.830 / 60.876% | 81.622 / 77.563% |
| Transferred with shuffled labels | 86.106 / 82.405% | 56.023 / 46.292% | 79.169 / 74.273% |
| Transferred without healthy differences | 86.106 / 82.405% | 69.035 / 54.363% | 81.866 / 76.268% |
| Trained on healthy boxes | 86.106 / 82.405% | 72.434 / 63.030% | 82.641 / 78.453% |
| Transferred at 0.5 | 86.106 / 82.405% | 68.198 / 60.568% | 81.356 / 77.606% |
| Transferred at 0.8 | 86.106 / 82.405% | 72.434 / 63.030% | 82.641 / 78.453% |

The transferred and target-trained classifiers produced identical per-photo counts. The lower threshold also expanded two small defects on photos 029 and 041. We selected 0.8 after inspecting these failures. This is retrospective evidence on a familiar benchmark. The transfer experiment holds the target out of classifier training only.

The selected method changed seven and six damaged photos respectively. It recovered 354,480 and 303,014 additional true pixels. Extra pixels increased by 6,672 in the first run and fell by 176,678 in the second. Mean structural Dice per damaged box rose from 27.038 / 24.235% to 29.667 / 27.019%. Both runs still missed 48 of 90 damaged boxes. Whole-region warnings on 047, 017 and 013 remain major sources of excess area.

## Five-product experimental replay

| Pooled Dice | Previous | With transferred classifier |
|---|---:|---:|
| Logical | 87.001 / 87.616% | 87.001 / 87.616% |
| Structural | 56.996 / 50.801% | 67.236 / 61.326% |
| Combined | 84.055 / 84.061% | 84.928 / 85.117% |

Structural misses remained 236 / 227 out of 432. Mean structural Dice reached 29.307 / 29.873%. Healthy and logical records were unchanged. We reloaded source training photos, refit their material encoders and repeated the classifier comparisons. All six sets of per-photo counts matched the exploratory run at both seeds. We reused the target material discovery and upstream predictions, checked annotation areas and classes across all 1,568 images per seed and independently aggregated counts. The stronger hybrid benchmark is separate.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --pairs
python -m unittest discover -s tests -p test_site_pair_transfer.py
```
