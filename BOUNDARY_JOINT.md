# Do inventory corrections and outline edits work together?

The [inventory review](FIVE_PRODUCT_PROGRESS.md) can expand missing-item warnings. The [boundary network](BOUNDARY_AFFINITY.md) can remove pixels near an edge. Adding the two gains measured in isolation would ignore their interaction on the same photograph.

The [joint evaluation](boundary_joint.py) starts from verified masks of the integrated seed 42 inspector. It fits the inventory review on healthy photographs of each product and runs it first. It then applies the same boundary network trained on all five normal collections to the resulting masks. We repeat the boundary fit at seeds 42 and 7. The upstream masks and inventory seed stay fixed.

We compare the original mask, inventory alone, inventory with conservative removal (trim95) and the [whole-mask safeguard](BOUNDARY_SUPPORT.md). The last option accepts the removal only when over half of the pixels are outside the three-pixel boundary band. This safeguard and the probability cutoff were designed using benchmark feedback. The two runs test sensitivity to boundary training on familiar products.

For each photo, the reader checks the original count triple. The evaluator checks the inventory triple against replay, rejects changes in alarm presence and requires the guarded result to match one of the two allowed triples. Equal counts can describe different masks. Both stages operate directly on image masks before scoring.

Each output line contains the boundary seed, product, inspector seed and results. Each group records annotated, overlapping and predicted pixels, defective photo count, overlap count, mean Dice percentage, healthy photo count and false alarms. The [report](boundary_joint_report.py) verifies the baseline against the paired counts and requires all five products for each fit. It pools integer pixel counts and weights photo means by the number of defective photographs.

## Reproduction

Use the directories and prediction archives in the [boundary setup](BOUNDARY_AFFINITY.md#reproduction). Each archive index corresponds to its position in the ordered roots. The runs may be split across invocations because training uses all five roots in the same order each time.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_joint "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{3,4,0}.xz
done | cmp - boundary_joint_first.txt
python -B -m unittest tests.test_boundary_joint_report tests.test_boundary_joint tests.test_partial_inventory tests.test_boundary_support
```

## First 952 photographs

On [the first three products](boundary_joint_first.txt), inventory scores equaled the original scores. The conservative removal increased all nine pooled metrics at both boundary seeds. The table shows combined Dice. Each pair lists boundary seeds 42 and 7.

| Product | Original | Conservative removal | With safeguard |
|---|---:|---:|---:|
| Pushpins | 94.149 | 94.281 / 94.292 | 94.166 / 94.186 |
| Connectors | 95.482 | 95.510 / 95.569 | 95.502 / 95.547 |
| Juice bottles | 88.295 | 88.380 / 88.456 | 88.382 / 88.458 |

The safeguard raised mean physical Dice on bottles from 77.961% to 78.170% and 78.245%. It also removed most of the combined gains on pushpins. These three products provide a control for running the new stages together. The key interaction requires breakfast boxes and screw bags, where the inventory reviewer actually changes predictions.

## Breakfast boxes

We compared [outline edits alone](boundary_boxes_control.txt) with the [joint evaluation](boundary_joint_boxes.txt) on 275 verified seed 42 predictions. The boundary fit changes between the two columns in each pair. The inventory fit stays the same.

| Variant | Pooled logical Dice | Pooled physical Dice | Pooled combined Dice | Mean combined Dice per defective photo |
|---|---:|---:|---:|---:|
| Original | 92.002 | 89.398 | 91.356 | 77.965 |
| Conservative removal alone | 92.012 / 92.031 | 89.443 / 89.462 | 91.375 / 91.395 | 78.024 / 78.054 |
| Inventory alone | 92.792 | 89.398 | 91.961 | 78.507 |
| Inventory then conservative removal | 92.808 / 92.833 | 89.443 / 89.462 | 91.984 / 92.008 | 78.572 / 78.604 |

Inventory alone accounted for most of the combined gain. Conservative removal added a small improvement in both fits. On physical defects, the same removal with or without inventory gave matching reported scores. The number of physical misses stayed at seven. The original, inventory and revised predictions left all 102 healthy photos clear. These are development results on the same images used to identify weaknesses.

```bash
for seed in 42 7; do
  python -B -m boundary_joint "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-1.xz
done | cmp - boundary_joint_boxes.txt
for seed in 42 7; do
  python -B -m boundary_affinity_check --removal "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-1.xz
done | cmp - boundary_boxes_control.txt
```

## Screw bags and the complete five-product comparison

The final 341 verified predictions complete the [joint measurements](boundary_joint_bags.txt). On screw bags alone, [conservative removal without inventory](boundary_bags_control.txt) raised combined Dice from 92.70% to 92.96% and 93.07%. Inventory alone reached 95.61%. Applying both stages in sequence reached 95.91% and 95.96%. All four original physical misses remained.

The report below pools exact counts from 1,568 photographs. Every variant passed all 15 pooled targets. There were no alarms on the 575 healthy products and no complete misses on 561 logical cases. All variants missed 18 of 432 physical cases entirely. The outline stage cannot initiate a new warning. A shared network was trained on normal crops from all five collections for each boundary seed. The seed 42 inspector and inventory model stay fixed.

| Variant | Pooled logical | Pooled physical | Pooled combined | Mean physical per photo | Mean combined per photo |
|---|---:|---:|---:|---:|---:|
| Original | 92.782 | 88.579 | 92.364 | 74.923 | 82.436 |
| Inventory only | 93.919 | 88.579 | 93.381 | 74.923 | 82.681 |
| Inventory and removal, 42 | 94.053 | 88.625 | 93.506 | 74.964 | 82.763 |
| Inventory and removal, 7 | 94.101 | 88.668 | 93.554 | 75.015 | 82.823 |
| With safeguard, 42 | 94.040 | 88.625 | 93.494 | 75.004 | 82.751 |
| With safeguard, 7 | 94.084 | 88.664 | 93.538 | 75.047 | 82.791 |

Every individual pooled score with inventory and conservative removal exceeded the corresponding original score at both boundary seeds. The safeguard slightly improved the mean on physical photos and reduced the mean on all defective photos together. The unsafeguarded conservative removal gave higher pooled logical and combined Dice, the two highest-priority measures. These are retrospective comparisons of predicted masks on a development benchmark.

```bash
for seed in 42 7; do
  python -B -m boundary_joint "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-2.xz
done | cmp - boundary_joint_bags.txt
for seed in 42 7; do
  python -B -m boundary_affinity_check --removal "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-2.xz
done | cmp - boundary_bags_control.txt
python -B -m boundary_joint_report boundary_joint_{first,boxes,bags}.txt
```
