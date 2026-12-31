# Can the model learn a stable inventory without knowing where parts belong?

The [grid alarm study](CONTEXT_POOL.md) missed nearly all logical screw-bag defects. If a part moves from one side of a bag to the other, a fixed-location comparison may see two large changes even when the inventory is correct. We therefore tried to learn measurements whose **sum** stays predictable as the parts move.

## Learning from normal images

Each image is reduced to a 32 × 32 grid. Each cell has ten measurements of color, contrast, brightness and texture. One [small network](normal_parts/cell_totals.py) transforms each cell into eight numbers. It sees no coordinates. We fit the same architecture separately on the normal training images of each product. Shuffling the cells of a finished descriptor grid preserves the image score. Actual image translations can still change descriptors near boundaries.

For each output channel we compare the variation of the whole-image sum across normal images with the sum of the individual locations' variations. A ratio below one indicates that changes at different locations tend to cancel. The training loss rewards small ratios and penalizes constant or redundant channels. The ratio is evaluated again on separate normal validation photographs. A low ratio alone cannot establish that the network counts individual objects.

The controls use the raw ten measurements, an untrained network and a network trained after independently shuffling the image order at each location in each batch. Shuffling preserves the observed features at each site and breaks the associations between sites. The [earlier scene model](normal_parts/scene_balance.py) used coordinates and trained against exchanges of entire sections. This experiment uses a finer grid and directly minimizes the relative variance of the totals.

## Predicting a shortage or an excess

The first alarm measures how far the eight totals differ from their training means, in units of their training standard deviations. To localize the discrepancy, we measure each cell's signed contribution to the sum of squared deviations. We keep positive contributions above half the largest interpolated contribution.

A second classifier sees only the eight transformed deviations. We train it to distinguish clean photographs from two kinds of artificial changes on the descriptor grid.

- **Removal** replaces a highly unusual square with the normal median at those locations.
- **Duplication** copies that square to another randomly chosen location.

Both edits can change more than one object or no object at all. The tests on clean photographs use new synthetic changes, with the median template and scale computed within the clean test collection solely for generating the edits. Untouched test photographs are scored independently of that template.

The classifier's alarm compares the combined evidence for both edits with the evidence for a clean image. Both alarm methods use their own highest normal validation score as a strict cutoff. When the classifier favors removal, the adaptive mask covers the area of normal movement estimated by smoothing the validation feature variation and applying Otsu's threshold. When it favors duplication, the mask uses the local contributions. Always using the movement area and always using local contributions provide two controls at identical alarm decisions.

## What repeated across seeds

Pairs show seeds 42 / 7. The variance ratio is the median across channels on normal validation images. Image AUROC compares real logical defects with clean test images. The first table uses the direct alarm on totals.

| Product | Shuffled ratio | Learned ratio | Raw AUROC | Random AUROC | Shuffled AUROC | Learned AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 37.40 / 47.32 | 0.29 / 0.33 | 72.97 | 71.17 / 63.46 | 71.03 / 66.49 | 80.12 / 78.05 |
| Breakfast box | 5.60 / 5.45 | 0.64 / 0.69 | 81.73 | 77.34 / 84.22 | 81.80 / 83.82 | 75.83 / 73.54 |
| Screw bag | 12.05 / 10.26 | 1.36 / 1.42 | 58.56 | 64.07 / 62.56 | 58.40 / 56.43 | 58.96 / 60.18 |
| Pushpins | 3.57 / 2.07 | 0.017 / 0.016 | 58.50 | 56.63 / 52.08 | 56.13 / 52.83 | 92.67 / 92.75 |
| Splicing connectors | 14.26 / 8.28 | 0.13 / 0.08 | 36.76 | 40.97 / 50.51 | 42.14 / 39.71 | 58.86 / 45.51 |

Pushpins showed the clearest relationship between stability and detection. The learned score flagged 84 / 82 of 91 logical defects but also 42 / 36 clean images. Breakfast boxes had stable learned totals yet worse ranking than raw features. The only product with a median learned ratio above one at both seeds was the screw bag. Its direct score flagged only four of 137 logical defects per seed.

## Do simulated changes teach the right decision?

The first column measures whether the classifier picks the correct edit direction on synthetic examples, with equal numbers of both edits. The other columns use the classifier's alarm on real test images. All three masks have the same accepted images. Mean logical Dice includes every logical image, with zero for a rejection.

| Product | Synthetic direction accuracy | Logical alarms | Clean alarms | Local Dice | Movement area Dice | Adaptive Dice |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 88.30 / 88.65 | 56 / 72 | 1 / 2 | 14.39 / 17.55 | 17.20 / 19.43 | 12.33 / 14.68 |
| Breakfast box | 55.56 / 58.66 | 35 / 32 | 0 / 0 | 5.34 / 5.33 | 9.71 / 8.68 | 5.34 / 8.68 |
| Screw bag | 84.29 / 84.29 | 0 / 3 | 0 / 0 | 0.00 / 0.46 | 0.00 / 0.80 | 0.00 / 0.86 |
| Pushpins | 96.50 / 96.38 | 81 / 83 | 39 / 34 | 13.69 / 13.56 | 15.31 / 15.54 | 20.65 / 20.56 |
| Splicing connectors | 79.69 / 79.13 | 18 / 8 | 2 / 4 | 1.53 / 0.71 | 3.02 / 4.00 | 1.53 / 0.64 |

Adaptive masking improved pushpin mean Dice over both fixed choices at both seeds. Pooled logical Dice reached 35.59% / 33.71% there. This is still far below the existing full detector. The synthetic screw-bag task succeeded much more often than real inspection. Copying a high-contrast region may introduce unrelated material, and replacing it with a median can remove several parts. The experiment leaves open whether a model that groups cells into individual objects before changing their counts will transfer better.

The full detector remains unchanged. This retrospective study used the same algorithm with separate normal fits on each product. It does not show generalization without target training photos.

## Reproduction

The initial descriptor showed small run-to-run differences that changed a few masks by up to three pixels in the trained model. We switched to integer-valued gradient and blur inputs and reran both seeds twice. The final per-seed outputs matched byte for byte. The [audit](normal_parts/cell_totals_results.py) checks image coverage, annotation areas, validation records, the unmodified synthetic controls and agreement of the raw baseline across seeds.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.cell_totals_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.cell_totals_results "$out" | cmp - <(xz -dc normal_parts_cell_totals_results.json.xz)
python -m normal_parts.cell_totals_results
python -m unittest tests.test_cell_totals tests.test_partition_context tests.test_context_pool tests.test_context_repair tests.test_distant_prediction tests.test_grid_context tests.test_set_context
```

The [collector](normal_parts/cell_totals_check.py) saves scores and pixel counts for each image in the [archive](normal_parts_cell_totals_results.json.xz).
