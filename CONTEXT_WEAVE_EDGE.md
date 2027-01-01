# Can an edge classifier transfer across products?

The [spatial review](CONTEXT_WEAVE_VOTE.md) prevented two networks from replacing a good prediction with a shared mistake far away. Even when all three agreed on the location, trimming every pixel rejected by both new models hurt 12 of 28 outlines. The fixed rule treated every disputed pixel equally. We tested whether local appearance helps distinguish excess background from a real defect near its edge.

## Training without real damage masks

For each product we trained two [edge classifiers](context_weave_edge.py) on normal training photos of the other four products. Each fit draws 48 photos from each source and six random patches per photo. The existing boundary simulator adds a colored or shaded ellipse, with some clean controls. It creates an imperfect initial prediction by shifting, shrinking, growing or keeping the target. We make an alternative by averaging the target on a coarser grid, thresholding, enlarging and shifting it slightly. This simulates the block boundaries of the material model. Only patches with some overlap and disputed pixels contribute.

At each disputed pixel we compare color with nearby pixels inside both masks and outside both masks. The network sees color differences, contrast between the two areas and their local coverage in windows of 5, 13 and 31 pixels. It predicts whether the disputed pixel belongs to the synthetic target. Seeds 42 and 7 change both the simulated examples and the network fit.

The held-out product contributes no training data to this edge classifier. The upstream detector and material networks still use normal photos of that product. This checks only the transfer of a final decision, and the five-product benchmark has informed development.

## Evaluation

We retained the earlier decision about which photos to review. The [runner](context_weave_edge_check.py) reconstructs all three masks on the 66 confirmed photos, then verifies every vote combination against the previous experiment. We require each pair to share a strict majority of both masks. Only pixels marked by the original and rejected by both alternatives are eligible for removal. We use the union of the two alternatives as the second mask. No pixel can be added.

For each eligible photo we keep histograms of the two scores, their average and their maximum. Thresholding the maximum requires both fits to vote for removal. The [report](context_weave_edge_report.py) verifies the totals against the old trim control and applies the changes to the complete 1,568-photo counts. Annotations are used only for scoring.

## Results

The optional refinement removes a disputed pixel only if both scores are below 0.05. These scores are network outputs without probability calibration. The five-product detector is unchanged by default.

| Product | Structural Dice before | After | Improved outlines | Worse outlines |
|---|---:|---:|---:|---:|
| Juice bottles | 87.126% | 87.136% | 4 | 0 |
| Breakfast boxes | 89.515% | 89.524% | 1 | 0 |
| Screw bags | 85.230% | 85.257% | 6 | 2 |
| Pushpins | 85.192% | 85.179% | 1 | 2 |
| Splicing connectors | 89.421% | 89.565% | 6 | 1 |
| **Pooled** | **88.703%** | **88.728%** | **18** | **5** |

The rule removed 1,571 false pixels and 192 correct pixels. Mean structural Dice rose from 75.551% to 75.609%. All 15 pooled targets still passed. Logical Dice stayed at 94.053% and combined Dice rose from 93.514% to 93.516%. The 575 healthy masks stayed clear. The same 417 of 432 damaged photos had some correct localization. This improves the average outline slightly and cannot recover complete misses.

| Removal policy | Pooled structural Dice | Mean structural Dice | Targets passed |
|---|---:|---:|---:|
| Original | 88.703% | 75.551% | 15 |
| Seed 42 below 0.05 | 88.737% | 75.633% | 15 |
| Seed 7 below 0.05 | 88.733% | 75.638% | 15 |
| Both below 0.01 | 88.716% | 75.573% | 15 |
| Both below 0.05 | 88.728% | 75.609% | 15 |
| Both below 0.20 | 88.739% | 75.654% | 15 |
| Both below 0.50 | 88.744% | 75.678% | 14 |
| Every disputed pixel | 88.698% | 75.567% | 14 |

The conservative two-model rule lost fewer correct pixels than either single fit at 0.05. Each single fit had slightly higher pooled Dice. The more aggressive 0.50 setting broke a product target despite scoring highest in the pooled comparison. The pushpin result remains fragile. At 0.05 the joint rule removed only nine pixels on pushpins and eight were correct.

## Reproduction

Use the vision environment with the existing completion archives and spatial vote records. Each process refits both fine material models and both edge classifiers. The report columns after the model, threshold and product are changed, improved, worsened, fewer correct pixels, lost overlaps, physical overlaps, correct pixels, predicted pixels, pooled structural Dice, mean structural Dice, combined Dice and total targets passed. The endpoints zero and one represent retaining every pixel and trimming every disputed pixel.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_weave_edge_check "$i" "${roots[@]}" | cmp - "context_weave_edge_$i.txt" || exit 1
done
python -B -m context_weave_edge_report
python -B -m unittest tests.test_context_weave_edge tests.test_context_weave_vote
```
