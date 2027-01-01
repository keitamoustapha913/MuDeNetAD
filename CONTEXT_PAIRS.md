# Learning when a cell contains extra parts

The [alignment study](CONTEXT_CELLS.md) showed why simply ignoring smaller patches is risky. A healthy cell may contain a thin fragment of color near its edge. A defective cell can contain two complete objects. Using just the largest patch for pose estimation can hide the second object.

## Teaching the difference

The [counter](context_pairs.py) receives the color spread in each automatically detected cell, resized to 24 by 24 pixels. We superimpose randomly sampled healthy cells by taking their pixelwise maximum. A convolutional network learns to distinguish these synthetic pairs from intact cells. The decision requires a logit above both zero and the highest healthy validation logit. Overlapping copies can look like one normal item.

The control measures whether colored area exceeds one and a half times the typical training area. We compare marking colored pixels directly with extending their outlines by one working pixel within cell boundaries. Both methods retain manual rules for drawing the mask.

The [single-image inspector](context_cell_inspector.py) prioritizes empty cells, then excess occupancy, then the centered appearance network. It uses no photograph identifier or product name. Its lattice and color assumptions limit which collections it can handle. An empty cell takes precedence across the entire photograph, which can suppress unrelated damage.

## Results on pushpins

Pairs give seeds 42 and 7. These comparisons use extended outlines and the same 310 development photos.

| Method | Logical Dice | Mean logical Dice per photo | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Centered appearance and vacancy | 90.85 / 90.83% | 71.20 / 71.08% | 37.67 / 39.16% | 90.20 / 90.18% |
| Also check colored area | 93.39 / 93.39% | 76.76 / 76.76% | 43.31 / 44.69% | 92.74 / 92.76% |
| Also check neural occupancy instead | 93.39 / 93.39% | 76.76 / 76.76% | 43.66 / 42.00% | 92.74 / 92.72% |

The neural counter matched the simple size check on logical localization. Neither method consistently won on physical damage. With the isolated rotation model the neural check recovered nine additional logical overlaps, increasing coverage from 69 to 78 of 91. With centering alone it improved outlines while keeping coverage at 78. All 138 healthy photos stayed clear. The centered neural combination touched only 18 of 81 damaged photos and averaged 14.43 / 13.61% structural Dice per damaged photo. The high combined score reflects large logical masks. The [hybrid results](FIVE_PRODUCT_PROGRESS.md) are unchanged.

## Reproduce

Use the [local environment](LIVE_INVENTORY.md). The audit replays previous counts. The verifier fits from healthy photos and predicts directly from each new image. It compares annotated area, intersection and predicted area for each photo separately. This checks counts rather than exact pixel identity.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_pairs_check .artifacts/five/pushpins | cmp - context_pairs_results.txt
python -B -m context_pairs_audit
python -B -m context_cell_verify .artifacts/five/pushpins
python -B -m unittest tests.test_context_cells tests.test_context_pairs
```

Both fresh fits matched all three recorded counts on every photograph, covering 620 comparisons.
