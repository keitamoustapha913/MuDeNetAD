# Teaching the decision network when trimming hurts

The [decision network](BOUNDARY_UTILITY.md) trained on a simulation where most proposed edits helped. On physical pushpin photographs most edits hurt. We tested whether the network needed more examples of an already correct warning.

On the same three source products we sampled 12 additional crops on each of 32 good validation photographs. A crop supplies two [intact masks](boundary_negatives.py), a filled ellipse and a bent stroke of random thickness. We paint each mask independently. A proposed trim that removes any of these annotated pixels gives a negative training example. Only marks that prompt an edit qualify. Across the three products there are 1,152 candidate marks per shape and seed.

The [comparison](boundary_negative_check.py) adds equal numbers of qualifying ellipses or strokes to the original decision training examples. The count equals the smaller of the two available counts. A further control uses every qualifying stroke. The decision threshold remains 0.9 throughout. All original simulations, the trained pixel classifier and the 622 starting masks remain fixed within each run. Both boundary networks train without pushpins or connectors. The original inspector has seen normal target images.

## Reproduction

Use the directories and archives in the [transfer setup](BOUNDARY_TRANSFER.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_negative_check "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{4,3}.xz
done | cmp - boundary_negative_results.txt
python -B -m unittest tests.test_boundary_negatives tests.test_boundary_utility tests.test_boundary_support tests.test_boundary_transfer tests.test_boundary_affinity tests.test_completion_compare
```

## Results

The [results](boundary_negative_results.txt) reproduced all earlier proposals and conservative decisions on the 622 photographs. Only 3 and 17 intact strokes triggered a trim out of 1,152 attempts per run. There were 27 and 21 qualifying ellipses. The matched comparisons therefore used all available strokes, so the extra all-strokes control is identical.

| Pooled physical Dice | Prior | Original decision | Extra ellipses | Extra strokes |
|---|---:|---:|---:|---:|
| Pushpins, 42 | 85.163 | 84.740 | 84.748 | 84.746 |
| Pushpins, 7 | 85.163 | 84.796 | 84.797 | 84.807 |
| Connectors, 42 | 89.383 | 89.580 | 89.576 | 89.584 |
| Connectors, 7 | 89.383 | 89.593 | 89.602 | 89.567 |

The extra strokes reduced harmful pushpin edits from 27 to 26 and 25 to 20, while retaining 8 of 8 and 9 of 11 helpful edits. Both runs still missed the physical target. This training exercise produced few examples of the failure it was intended to correct, so it provides weak evidence about the effect of shape. We did not adopt the correction.
