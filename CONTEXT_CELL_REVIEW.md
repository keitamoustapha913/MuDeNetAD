# Reviewing a single photograph of repeated components

[ReviewedCells](context_cell_review.py) combines the [component inspector](CONTEXT_TAIL.md), [silhouette separation](CONTEXT_UNMIX.md) and [bent-tip review](CONTEXT_BEND.md). It fits on arrays of healthy training and validation photographs. A prediction takes a single BGR image at the training resolution and the requested output shape. It has no access to the dataset path, defect class, annotation or results files.

The first inspection determines which review is appropriate.

- If the original prediction is empty, both deformation networks must warn about the same aligned component. We highlight the expected extension and visible bright material.
- If any cell is vacant, we keep the original warning.
- If exactly one cell has excess occupancy, the silhouette model can select the unusual object. We require its peak foreground score to reach 0.9 and its proposed mask to occupy between one third and two thirds of the original warning.
- Otherwise we keep the original prediction.

The peak threshold, area limits, occupancy checks and order of reviews are engineered. We chose these after examining results on the same development photographs. The grid detector also limits applicability to products with a compatible repeated layout.

## Verification

The verifier trains the entire inspector from healthy images and runs each photograph separately. It counts annotated, correctly highlighted and predicted pixels for each photograph. A separate batch calculation retrains the occupancy counter and verifies its original warnings before applying the area check to recorded proposals. The comparison includes unchanged images and gives vacancy warnings priority. Counts can verify the reported overlap metrics but cannot establish that two masks are pixel-for-pixel identical.

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_cell_review_verify .artifacts/five/pushpins 42
python -B -m context_cell_review_verify .artifacts/five/pushpins 7
python -B -m unittest tests.test_context_cell_review tests.test_context_unmix tests.test_context_pairs tests.test_context_cells tests.test_context_tail tests.test_context_completion tests.test_context_bend
```

## Results on pushpins

The baseline is the standalone inspector before either review. Each row covers 310 photographs, including 81 with physical damage.

| Configuration | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Damaged photos with overlap |
|---|---:|---:|---:|---:|---:|
| Baseline seed 42 | 93.386% | 52.601% | 92.805% | 28.817% | 35 |
| Both reviews seed 42 | 93.386% | 57.341% | 92.910% | 32.853% | 38 |
| Baseline seed 7 | 93.386% | 51.721% | 92.796% | 26.332% | 33 |
| Both reviews seed 7 | 93.367% | 57.569% | 92.898% | 33.006% | 40 |

Both fits kept all 138 healthy photographs clear and overlapped 78 of 91 logical defects. Separation alone achieved 57.454% structural Dice at seed 42 and 57.386% at seed 7. Adding deformation review increased the number of damaged photos reached in both runs, with a small decrease in pooled structural Dice at seed 42. The combined inspector still missed 43 and 41 damaged photographs. It remains experimental and separate from the [hybrid five-product benchmark](FIVE_PRODUCT_PROGRESS.md).

Both fresh fits matched all three reference pixel counts on every photograph, covering 620 comparisons.
