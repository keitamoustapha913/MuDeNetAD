# Can a shared surface network recognize damage on an unfamiliar product?

The [mark classifier](SHARED_MARK_PROFILE.md) located a point inside 563 of 763 simulated cuts but accepted just three. We tested whether a network could learn to score every location directly. **Keep the existing inspector.** The new network improved on several simulated challenges and performed poorly on real full photographs. None of the main benchmark masks changed.

## Holding out each product in turn

The [network](normal_parts/shared_dense_damage.py) sees no product name, part coordinates, real defects or real annotation masks during fitting. Each of five experiments excludes one product from the initial training. For each of the other four products we take four random patches per photo from 96 healthy training photos. This gives 1,536 patches, each resized to 80 by 80 pixels.

We start with the surface shading convolutional network and train it from scratch for 500 batches of ten. For practice we draw irregular paths of different widths and change the texture, shading and brightness there. One fifth of examples are left untouched on average. The network predicts a grid of damage scores at half the image resolution. Two test simulators generate curved splits and cavities with rims using different procedures from this training generator.

The frozen model uses healthy validation images of the excluded product only to set an alarm threshold. The adapted model starts with the same weights and takes 160 additional training steps on simulated changes in healthy target patches from the first 96 photos. It sets its own threshold the same way. This comparison includes extra training steps as well as a change of training material. The five exclusions use separate weights and the same algorithm.

## What transferred across the five products?

The [five-product comparison](shared_dense_transfer.txt) uses 256 new patches per product, four from each of the next 64 healthy training photos. We apply each test simulator once to each patch. For real damage we use all 432 structural test photos and 575 healthy test photos. We resize each full image to 160 by 128, including nonstandard aspect ratios. The network processes one view. Patches and full images have separate thresholds, each set at the largest corresponding healthy validation score or zero, whichever is higher. We keep positive connected regions containing a score above that threshold.

A peak counts if the highest score lands on damage regardless of threshold. A hit requires at least one predicted pixel on damage. Each pair shows seeds 42 and 7. Both use the same test examples. The healthy patches for the two synthetic rows are identical.

| Evaluation | Frozen peaks | Adapted peaks | Frozen hits | Adapted hits | Frozen healthy alarms | Adapted healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| 1,280 cuts | 427 / 461 | 621 / 642 | 18 / 12 | 72 / 66 | 7 / 5 | 1 / 7 |
| 1,280 cavities | 611 / 588 | 913 / 873 | 29 / 29 | 139 / 78 | 7 / 5 | 1 / 7 |
| 432 real defects | 10 / 25 | 20 / 16 | 5 / 5 | 5 / 1 | 11 / 11 | 4 / 9 |

The gains depend on the product. For cavities in run 42, pushpins contributed 120 of 139 adapted hits. In run 7, connectors contributed 67 of 78. Adaptation lost every simulated cavity hit on screw bags in both runs. The real-photo peaks were rarely correct even before applying a threshold. Changing the cutoff alone cannot explain the problem. Full photos differ in scale, context and defect appearance from the training patches. This experiment does not isolate those effects.

## Returning to the original 763-item challenge

The [item comparison](shared_dense_items.txt) uses the same 763 automatically located items on 255 additional healthy breakfast boxes and the same edits as the [previous challenge](shared_mark_profile_challenge.txt). We start with the network trained on the other four products. This time adaptation uses 288 automatically located items from the first 96 healthy boxes. The two item groups share the network. The original inventory model still supplies the locations and groups.

We average four quarter-turn views. The strongest point inside the central 16-cell radius of the 40 by 40 score grid must fall in the simulated damage and exceed the maximum healthy peak for the group. Calibration uses healthy training and validation crops. The count of clean alarms is per item, not per photograph.

The centered comparison subtracts the mean training score map of the group to discount recurring responses. For the learned variant we try eleven subtraction weights from zero through one. We choose the smallest weight that maximizes correct above-threshold peaks on two practice edits per healthy validation item. The practice generator uses the irregular paths seen in training. The evaluation uses separate curved cuts and cavities.

| Isolated check | Cuts accepted of 763 | Cavities accepted of 763 | Healthy items flagged of 763 |
|---|---:|---:|---:|
| Frozen | 6 / 3 | 16 / 11 | 2 / 3 |
| Frozen, centered | 28 / 21 | 25 / 11 | 9 / 7 |
| Adapted | 67 / 4 | 285 / 10 | 1 / 6 |
| Adapted, centered | 57 / 42 | 78 / 17 | 2 / 5 |
| Adapted, learned weight | 67 / 41 | 285 / 50 | 1 / 14 |

The earlier rule accepted 3 / 3 cuts and 22 / 23 cavities. The learned weight improves on both counts, with a large false alarm cost in the second run. It selected zero in both groups in run 42 and 0.1 only for the larger group in run 7. The method is sensitive to small changes in calibration and training. Reusing the validation backgrounds to choose the weight also limits the evidence.

**Research decision.** Use the dense network as an experimental comparison. Its full-image results do not justify adding it to the main inspector. The next comparison should test the same real defects in full frames and at native crop scale, so the effect of losing fine detail can be measured separately from the simulator mismatch. These results come from a development benchmark and do not establish blind generalization.

## Reproduction

Run from the repository root with the project environment. The first command trains five separate source models per seed. The second repeats the breakfast-box exclusion and evaluates the item groups. Keep the listed order for identical crop sampling.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.shared_dense_transfer ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors}
python -m normal_parts.shared_dense_items .artifacts/cross/breakfast_box \
  ~/Downloads/juice_bottle .artifacts/cross/screw_bag .artifacts/five/{pushpins,splicing_connectors}
```
