# Distinguishing a broken object from an empty cell

Eight damaged pushpin images triggered whole-cell warnings of more than 12,000 pixels each. The largest defect among those eight covered 534 pixels. The [occupancy model](SHARED_CELLS.md) had learned that too little material signals a missing object. A surviving fragment can also trigger that alarm.

## What changed

We ran the same repeated-array discovery on healthy photos from all five products. Only pushpins qualified. The [first network](normal_parts/shared_break.py) erased parts of healthy foregrounds and tried to reconstruct the missing pixels directly from a cell. It struggled to place the missing portion when the surviving piece was rotated. In structural photo 018 both runs drew an outline with no correct pixels.

The [optional cell review](normal_parts/shared_cell_detail.py) reuses the [aligned fragment decoder](normal_parts/grid_fragment.py). It compares candidate breaks of a healthy template at different orientations, then places the surviving fragment in a common coordinate system. A network trained on partial healthy examples predicts the missing portion. In photo 018 this recovered 150 of 237 pixels at seed 42, although the mask was still too large at 479 pixels.

A separate check handles unusual surface colors. Healthy cell interiors at the 640-pixel long edge define the color distribution. A five-pixel neighborhood must exceed the strongest healthy validation response. We train a small network on recolored or shifted material from healthy crops. Its inputs describe local color rarity, channel differences and brightness or color differences from the cell median at three scales.

The fragment decoder takes priority. A rare-color mask needs at least 25 pixels and at least 1% of the existing warning area. This prevents a few unusual pixels from replacing large logical warnings. For rare regions of at least 100 pixels, we use the network's high-confidence outline when it expands coverage by over 25%. Otherwise the simpler color mask wins. The selected array route starts directly from occupancy and divider predictions. The earlier location-based texture fallback added incorrect pixels without increasing physical hits after these changes.

## Pushpin comparison

Pairs show seeds 42 / 7 on the same test photos. Hits require at least one correct pixel on a damaged photo. The intermediate methods retain the earlier texture fallback. The unaligned control uses the total predicted missing probability and 0.25 pixel cutoff.

| Review | Pooled structural Dice % | Mean structural Dice % | Physical hits out of 81 | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|
| Previous | 16.76 / 14.59 | 14.96 / 13.13 | 31 / 33 | 0 / 0 |
| Unaligned decoder | 27.87 / 23.00 | 16.23 / 14.75 | 33 / 34 | 0 / 1 |
| Aligned template | 37.99 / 32.48 | 29.50 / 27.67 | 40 / 42 | 0 / 0 |
| Aligned decoder | 38.06 / 32.74 | 29.29 / 27.67 | 40 / 42 | 0 / 0 |
| Decoder and unrestricted color mask | 59.29 / 53.59 | 46.30 / 46.48 | 51 / 51 | 0 / 0 |
| Selected review | **62.04 / 62.01** | **47.00 / 47.43** | **50 / 50** | **0 / 0** |

The aligned template and decoder were close. These comparisons do not isolate alignment from changes to the training examples and alarm rule. Unrestricted color replacement lost a logical hit in both runs. The selected review preserves the earlier pixel counts on all 91 logical and 138 healthy photos. Logical Dice remains 93.76 / 93.68% and combined Dice reaches 93.28 / 93.21%. Both runs still miss 31 damaged products completely.

Across all five products, pooled logical Dice is 85.42 / 85.47%, structural Dice 75.84 / 75.65% and combined Dice 84.59 / 84.60%. Eleven of fifteen product targets pass. These figures reuse the four unchanged routes from the [previous study](SHARED_FACE.md). We chose the thresholds and review sequence after inspecting benchmark results. Training used healthy images only. The method retains engineered pose and mask rules.

## Reproduction

Run in the repository vision environment. The first command checks array eligibility on all five collections. The second measures the selected route's component predictions. The live comparison refits the array inspector and checks actual area, predicted area and overlap for all 310 photos per seed.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7; do
    python -B -m normal_parts.shared_break_check "$seed" "${roots[@]}" | gzip -9n | base64 > "shared_break_$seed.txt"
    python -B -m normal_parts.shared_cell_detail_check "$seed" "${roots[3]}" | gzip -9n | base64 > "shared_cell_detail_$seed.txt"
    python -B -m normal_parts.shared_cell_detail_live "${roots[3]}" "$seed"
done
python -B -m normal_parts.shared_break_report
python -B -m normal_parts.shared_cell_detail_report
python -B -m unittest tests.test_shared_break
```

For inference use CellReview.learn(train, valid, seed) with the arrays in the [live example](SHARED_LIVE.md). Its predict method takes a single image. The default Inspector remains unchanged.
