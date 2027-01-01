# Do faint edges teach the network to keep a complete scratch?

Only 3 and 17 of 1,152 [intact strokes](BOUNDARY_NEGATIVES.md) prompted a harmful edit. A thin shape alone rarely produced the mistake we wanted to teach the network to avoid. We tested whether the visibility of the damaged area matters.

For each of those same strokes, [the simulator](boundary_fading.py) reduces the painted contrast to 10% within a random distance of 0.5 to 2.5 pixels of the edge. The interior retains its original contrast. A control applies the mean of these multipliers across the entire stroke. The controls match in shape, source crop, paint and average multiplier inside the mark. Local color differences and rounding can still change their average visible contrast. Some very thin marks have no distinct interior. Both versions use the entire original stroke as their target.

Only strokes that trigger a proposed removal enter decision training. The matched-size comparison uses the first qualifying examples up to the smaller group count. These subsets can differ in source images and difficulty. A separate fit uses every qualifying faded stroke. All fits retain the original simulated training examples and 0.9 decision threshold.

The decision and pixel networks use good photographs from bottles, boxes and bags. The original inspector has seen normal pushpins and connectors. Both runs use the same starting masks from seed 42. The [evaluation](boundary_fading_check.py) checks that the original scores, ungated trim and original decision model reproduce the earlier measurements.

## Reproduction

Use the [transfer setup](BOUNDARY_TRANSFER.md#reproduction) to prepare roots and prediction archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_fading_check "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{4,3}.xz
done | cmp - boundary_fading_results.txt
python -B -m unittest tests.test_boundary_fading tests.test_boundary_negatives tests.test_boundary_utility tests.test_boundary_support tests.test_boundary_transfer tests.test_boundary_affinity tests.test_completion_compare
```

## Outcomes

The [measurements](boundary_fading_results.txt) show 355 and 395 harmful trims among 1,152 faded marks per run, versus 3 and 13 for uniform fading. These are counts of training examples. The table shows pooled physical Dice on real photos.

| Product and boundary seed | Original mask | Earlier decision | Matched uniform | Matched faded | All faded |
|---|---:|---:|---:|---:|---:|
| Pushpins 42 | 85.163 | 84.740 | 84.740 | 84.761 | 84.963 |
| Pushpins 7 | 85.163 | 84.796 | 84.801 | 84.832 | 85.069 |
| Connectors 42 | 89.383 | 89.580 | 89.580 | 89.568 | 89.591 |
| Connectors 7 | 89.383 | 89.593 | 89.575 | 89.561 | 89.602 |

Using every faded example reduced harmful pushpin edits from 27 to 12 and 25 to 9. Helpful edits also fell from 8 and 11 to just 4 in each run. Mean physical Dice reached 80.523% and 80.520%, below the original 80.648%. Connector physical Dice improved over the original in both runs. The richer simulation taught caution, but pushpin physical Dice still declined and one run fell below 85%. The integrated detector remains unchanged.
