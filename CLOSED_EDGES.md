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

## Can one network choose the outline?

The original agreement rule required more than half of the smaller outline to overlap the other one and then took the larger region. We tested whether a [shared neural scorer](normal_parts/outline_pairs.py) could learn to choose an outline without either instruction. The detector still uses the existing contour extractor and normal reference distances. At least two outlines must exceed both normal limits before the network gets to choose.

### Training from normal images

We copied one closed region from a normal photograph to another location in the same photograph, varying scale, brightness, color and shadow. The training mask marks the pasted region and excludes its simulated shadow. We ran the complete outline search on the edited photograph without supplying the insertion coordinates. Among 1,776 successful training edits, 153 produced multiple unusual outlines. These yielded 720 ordered examples, including both orders of each pair. The training examples from one photograph are correlated.

Each pair compares the strongest proposal with one alternative. Its nine measurements describe the overlap relative to each area, the first outline's fraction of their summed areas, two novelty scores and four differences in local appearance. The network predicts how much the first outline overlaps the synthetic target. It selects the candidate with the highest prediction over all ordered pairs. A second training objective rewards preferring the better region, weighting each mistake by the difference in Dice. Neither objective uses real anomaly annotations.

For transfer, we excluded each product in turn from neural training. Each held-out product still provided its own normal reference collection and calibration images. The appearance control excludes the three area and overlap measurements. It keeps novelty and appearance differences.

### Where selection helps

The table shows mean Dice percentages **only on images with at least two eligible outlines**. Each pair of values gives seeds 42 / 7. We count a rejected pair as zero. The same synthetic edits were used at both initialization seeds. The stress set uses new edits on normal test photos, separate from the training and calibration images.

| Selector | 51 simulated test cases | 31 real structural cases |
|---|---:|---:|
| Original overlap rule | 72.59 | 38.08 |
| Strongest novelty score | 75.41 | 43.11 |
| Largest eligible outline | **76.26** | **45.09** |
| Shared Dice prediction | 76.11 / 76.11 | 43.67 / 43.64 |
| Shared pairwise preference | 76.22 / 76.21 | 43.57 / 43.61 |
| Dice prediction trained on the other four products | 76.19 / 76.19 | 43.38 / 43.68 |
| Other four products without area and overlap | 71.79 / 72.50 | 42.73 / 42.43 |

The shared scorer improved on the original agreement rule. Simply picking the largest eligible outline scored higher. The transfer comparison suggests geometry was helpful on simulated edits. The difference on real defects was smaller. Benchmark feedback informed the experiments.

**Coverage is the larger limitation.** Of 575 simulated test images, 492 had no unusual outline, 32 had one and 51 had at least two. Counting missing predictions as zero, the shared scorer achieved 6.75% mean Dice over all 575. Of 432 real structural images only 31 had a pair, and just 9 of 561 logical images had a pair. None of the 575 unedited clean images had a pair. This last result follows from the eligibility check and gives no evidence that the network can reject clean pairs.

### Effect on the full detector

Replaying the earlier empty-mask condition left only breakfast-box image 019 eligible for a change at either seed. The shared network, the network trained without breakfast boxes, the pairwise model and the largest-outline control all recovered 1,387 annotated pixels in a 1,429-pixel mask. These are the same counts as the existing two-outline fallback. The full detector's reported scores therefore stayed unchanged. The learned alternative remains optional.

### Reproduce the comparison

Use the environment and roots array above. The [collector](normal_parts/outline_pairs_check.py) saves counts and measurements for each proposal. A preliminary nearest-neighbor search can discard an outline only if it finds an actual normal example within the raw limit. All survivors undergo both exact distance checks. Ties preserve the original contour order. A separate exact-search run reproduced all training, validation and real test records for every product. It did not include the additional synthetic stress split. The [audit](normal_parts/outline_pairs_results.py) checks the earlier strongest and enclosing mask controls for every real image, plus consistency of the paired area measurements. Two runs from the original photos produced byte-identical [archives](normal_parts_outline_pairs_results.json.xz).

```bash
out=$(mktemp -d)
for root in "${roots[@]}"; do
    python -m normal_parts.outline_pairs_check "$root" > "$out/${root##*/}.json"
done
python -m normal_parts.outline_pairs_results "$out" | cmp - <(xz -dc normal_parts_outline_pairs_results.json.xz)
python -m normal_parts.outline_pairs_results
python -m unittest tests.test_outline_pairs tests.test_closed_edges
```

For inference, pass the five synthetic training dictionaries in archive order to `fit_shared`. Then use `RankedEdgeDetector.learn(train, val, ranker, seed)` to fit the normal target model and call `predict(image)`. The ranker never needs test rows. Direct inference on the original breakfast-box photograph reproduced the archived overlap and area at both seeds.
