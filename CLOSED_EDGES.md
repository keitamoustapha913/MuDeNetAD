# Finding a foreign object between learned components

The previous detector missed 15 of 90 breakfast-box structural defects at seed 42 and 17 at seed 7. Image 019 shows a pale object on the pale tray between the fruit and the compartment wall. A detector looking only inside fruit crops cannot reliably find it. The earlier full prediction was empty at both seeds.

## A whole-image comparison

[EdgeMemory](normal_parts/closed_edges.py) builds a separate reference collection from each product's normal training images. The algorithm and parameters are the same across all five products. It takes no product name or component coordinates.

1. Find closed outlines at two smoothing scales and remove very small, very large and highly concave regions.
2. Sample a grid centered on each outline and scaled by its bounding box. Measure the mean and standard deviation of each color channel in four concentric regions. The outer regions capture the surroundings.
3. Find the nearest normal example in two ways. The first uses the original 24 measurements. The second scales each measurement by its variation across normal examples. Set a separate limit for each distance using its largest value on normal validation images.
4. An outline must exceed both limits. Rank outlines by the weaker of their two ratios to those limits. Require another qualifying outline with a different area and an intersection covering more than half of the smaller mask. Use the largest supported outline paired with the top candidate.
5. Keep every nonempty prediction from the earlier detector. The new branch can only fill empty predictions.

This is a nonparametric appearance model with engineered proposals and a hand-designed agreement rule. It addresses coverage outside known components. Learning the outlines and the decision rule remains open.

## Results

On image 019 the most unusual contour covered 794 annotated pixels out of 802 predicted pixels. A second unusual contour followed the outer edge. The larger mask covered 1,387 of 1,466 annotated pixels with 42 extra pixels, giving **95.82% Dice**. The ground truth was used to evaluate the choices and informed development. It is absent from prediction and calibration.

| Breakfast-box metric | Previous 42 / 7 | Strongest joint score 42 / 7 | Two outlines 42 / 7 |
|---|---:|---:|---:|
| Structural misses | 15 / 17 | 14 / 16 | 14 / 16 |
| Mean structural Dice | 57.69 / 56.32 | 58.47 / 57.10 | 58.75 / 57.39 |
| Pooled structural Dice | 87.43 / 87.62 | 87.46 / 87.65 | 87.49 / 87.67 |
| Pooled combined Dice | 88.28 / 88.43 | 88.29 / 88.43 | 88.30 / 88.44 |

The [subsampling check](normal_parts/closed_edges_stability.py) kept 280 of 351 training images and 49 of 62 validation images, sampled without replacement. Nine of ten draws recovered the same pixel counts. Draw 0 returned an empty mask. This measures sensitivity on one known defect. It does not estimate accuracy on new products.

## Five-product check

The strongest joint score alone added false alarms on three pushpin images and three connector images. Requiring overlapping outlines eliminated all six. With this condition, only breakfast-box structural image 019 changed across 1,568 test images at each seed. Clean predictions and logical masks were unchanged. All 15 pooled goals passed at each seed.

We fit the new branch twice on each of the five products. Both runs produced byte-identical reports, including the normal limits and all candidate pixel counts. Each mask passed a PNG round trip before counting. We replayed the previous detector from its archived counts at seeds 42 and 7. The new branch is deterministic and uses the same normal references for both seeds. These two improvements therefore reflect the same recovered defect. The edge settings and confirmation rule were selected after inspecting benchmark errors. An independent evaluation remains necessary.

## Reproduce

Run from the repository root in the five-product environment. The [branch evaluation](normal_parts/closed_edges_check.py) reads the original images. The [replay](normal_parts/closed_edges_results.py) checks matching image sets, truth areas and proposal counts before applying the empty-mask condition.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for root in "${roots[@]}"; do
    python -m normal_parts.closed_edges_check "$root" > "$out/${root##*/}.json"
done
python -m normal_parts.closed_edges_results "$out" | cmp - normal_parts_closed_edges_results.json
python -m normal_parts.closed_edges_results
root=.artifacts/cross/breakfast_box
python -m normal_parts.closed_edges_stability "$root" "$root/test/structural_anomalies/019.png"
python -m unittest tests.test_closed_edges
```

For inference, `ClosedEdgeDetector.learn(train, val, seed)` wraps the previous `BandDetector`. Its `predict(image)` takes the same 640-pixel long-edge BGR image as the rest of the pipeline.
