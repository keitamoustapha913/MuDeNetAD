# Can normal images tell us when to leave an outline alone?

The [faint-edge experiment](BOUNDARY_FADING.md) reduced harmful edits, yet its fixed decision threshold still admitted too many on pushpins. We kept both networks fixed within each run. We asked whether synthetic examples on the product being inspected provide a more useful threshold.

The [calibrator](boundary_calibration.py) paints 12 intact strokes on each of 32 good validation photographs per target. It keeps only the faded strokes where the pixel network proposes removing part of the mark. On each one the decision network estimates the benefit of the edit. Every removal here is harmful by construction. We use either the upper empirical 95th percentile or the maximum of these scores. The decision must strictly exceed that cutoff. With no examples, we decline every edit.

The percentile limits accepted harmful edits **on the simulated calibration sample**. It makes no guarantee on real photographs. The maximum is a stricter control. The [experiment](boundary_calibration_check.py) also exchanges the two products' cutoffs to check whether product matching matters. No real defect labels enter calibration. Both networks train on the same three source products as before. The cutoffs use healthy target images, and the original inspector also learned from normal target images. Both runs use the same seed 42 inspector masks. Decisions about what to investigate came from development benchmark failures.

## Reproduction

Use the directories and archives in the [transfer setup](BOUNDARY_TRANSFER.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_calibration_check "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{4,3}.xz
done | cmp - boundary_calibration_results.txt
python -B -m unittest tests.test_boundary_calibration tests.test_boundary_fading tests.test_boundary_negatives tests.test_boundary_utility tests.test_boundary_support tests.test_boundary_transfer tests.test_boundary_affinity tests.test_completion_compare
```

## Results on 622 photographs

The [records](boundary_calibration_results.txt) end with local and exchanged calibration summaries. Each lists eligible proposals, the 95th percentile and the maximum. The earlier fixed decision and the prior scores were reproduced at both seeds.

| Product and network seed | Eligible | Maximum | Original physical Dice | Fixed | Local 95th | Local maximum | Exchanged maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pushpins 42 | 123 | 0.9803 | 85.163 | 84.963 | 84.891 | 85.039 | 84.987 |
| Pushpins 7 | 124 | 0.9797 | 85.163 | 85.069 | 85.081 | 85.163 | 85.069 |
| Connectors 42 | 112 | 0.9473 | 89.383 | 89.591 | 89.617 | 89.584 | 89.511 |
| Connectors 7 | 150 | 0.9293 | 89.383 | 89.602 | 89.593 | 89.591 | 89.549 |

The local maximum beat the exchanged maximum on pooled physical Dice for both products at each seed. It restored the 85% pushpin target in the first run. On pushpins it reduced harmful physical edits from 12 to 8 and 9 to 4 compared with the fixed threshold. Helpful edits fell from 4 to 2 in the first run and stayed at 4 in the second. Mean physical Dice reached 80.582% and 80.651% against the original 80.648%. The first fit still damaged some already useful outlines. On connectors both local maxima gave slightly lower physical Dice than the fixed decision. The result supports product calibration over swapping cutoffs on these photographs, with no consistent physical gain over the original pushpin masks. The integrated detector remains unchanged.
