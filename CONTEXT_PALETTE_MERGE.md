# When color and component warnings disagree

The [color fallback](CONTEXT_PALETTE.md) cannot fix a misplaced or oversized component warning because it only handles empty masks. On pushpin photograph 052, the seed 42 component warning covered 2,108 pixels, of which 927 were correctly placed. The color warning covered 1,152 pixels with 897 correct. This motivated a comparison of the cost of dropping true pixels with the benefit of removing excess area.

## Direct evaluation

We trained [ReviewedCells](context_cell_review.py) and the [color network](context_palette.py) together in the same process, each with healthy training and validation photos. For every test image we ran the original fallback and generated alternative masks before loading the annotation. We compared three outlines and three ways to combine them.

- **Blur** retains the original color warning.
- **Raw** keeps pixels in that warning whose unsmoothed network score exceeds the 99.5th percentile of unsmoothed scores on healthy validation images.
- **Peak** keeps pixels whose smoothed score exceeds the highest healthy validation value.

**Empty** only adds a color warning where the component prediction is empty. **Smaller** also replaces a larger component warning if the two overlap. **Color** gives a nonempty color warning precedence. In every case an empty color prediction leaves the original component prediction intact.

The alternatives are engineering choices evaluated after inspecting test errors. The experiment uses the same development photographs as earlier studies.

## Results on 310 photographs

The original fallback reproduced all recorded pixel counts on all 310 photographs at each seed. The table shows structural Dice in percent at seeds 42 and 7.

| Outline | Empty | Smaller | Color |
|---|---:|---:|---:|
| Blur | 64.70 / 65.62 | 66.47 / 67.63 | 66.47 / 67.59 |
| Raw | 65.75 / 66.48 | 67.84 / 68.68 | **68.19 / 68.88** |
| Peak | 64.92 / 65.78 | 66.80 / 67.85 | 66.86 / 67.85 |

The [PalettePriority wrapper](context_palette_merge.py) implements the Raw and Color combination. Its smoothed score still decides whether to warn, but the unsmoothed score removes nearby pixels that owe their warning to a neighbor. On photo 052 at seed 42 the selected outline covered 904 pixels with 837 correct. It lost 90 true pixels compared with the original component prediction but removed 1,114 false positives.

| Seed | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo |
|---|---:|---:|---:|---:|
| 42 | 93.386% | 68.189% | 93.040% | 51.108% |
| 7 | 93.367% | 68.883% | 93.030% | 52.252% |

All nine policies kept the same coverage. They reached 78 of 91 logical defects and 54 or 57 of 81 physical defects, and left 138 healthy photographs clear. This experiment improved the area of existing warnings. The remaining 27 or 24 missed cases require new evidence. The policy was selected on these photographs and has no independent generalization result. The [five-product hybrid](FIVE_PRODUCT_PROGRESS.md) is unchanged.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
for seed in 42 7
do
    python -B -m context_palette_merge_check "$root" "$seed" | cmp - "context_palette_merge_$seed.txt"
done
python -B -m context_palette_merge_audit "$root"
python -B -m unittest tests.test_context_palette_merge tests.test_context_palette tests.test_context_cell_review
```
