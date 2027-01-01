# Does a warning have enough interior to support trimming?

In the [transfer test](BOUNDARY_TRANSFER.md), a classifier trained on normal bottles, breakfast boxes and screw bags improved connector outlines but reduced physical Dice on pushpins. We kept both target products out of boundary training and repeated the same two fits on the same 622 initial predictions.

A narrow region can lie entirely inside the three-pixel band that the classifier can edit. Such a region offers little evidence of a stable interior. The [experiment](boundary_support.py) applies three safeguards to the same neural proposal. The core rule permits removal only from connected components containing at least one pixel outside the band. The majority rule requires more than half of a component to remain outside the band. The whole rule applies that same majority check once across the entire warning. These are engineered checks on predicted masks. None uses the product name or annotation during inspection.

We also sort nonempty physical warnings by predicted pixel count and divide each collection into equal thirds. The size breakdown uses the original unguarded proposal. Empty warnings cannot change and stay in the headline scores. The four empty connector warnings are omitted from the size analysis.

## Reproduction

Use the [same input order and verified archives](BOUNDARY_TRANSFER.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_support "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{4,3}.xz
done | cmp - boundary_support_results.txt
python -B -m unittest tests.test_boundary_support tests.test_boundary_transfer tests.test_boundary_affinity tests.test_completion_compare
```

## Results

The [measurements](boundary_support_results.txt) reproduced all unguarded scores and effect counts. Each size record contains the group count, minimum and maximum initial area, losses, gains and mean change in Dice points.

| Physical warnings by predicted size | Smallest third | Middle third | Largest third |
|---|---:|---:|---:|
| Pushpins, 42 | −1.257 | −0.263 | −0.263 |
| Pushpins, 7 | −0.778 | −0.383 | −0.189 |
| Connectors, 42 | +0.085 | −0.002 | +0.426 |
| Connectors, 7 | +0.141 | −0.111 | +0.410 |

Each third contains 27 photographs. Pushpin warnings in the smallest third covered 30–218 pixels and suffered the greatest mean loss. Warnings in the largest third also declined. Size alone does not explain the difference between products.

| Pooled physical Dice | Original | Unguarded | Any core | Majority or whole |
|---|---:|---:|---:|---:|
| Pushpins, 42 | 85.163 | 84.733 | 84.734 | 85.116 |
| Pushpins, 7 | 85.163 | 84.802 | 84.805 | 85.139 |
| Connectors, 42 | 89.383 | 89.612 | 89.612 | 89.541 |
| Connectors, 7 | 89.383 | 89.596 | 89.596 | 89.577 |

Both majority checks restored the 85% pooled physical target on pushpins by leaving almost all physical warnings unchanged. One improved and two worsened per fit. Mean pushpin physical Dice remained slightly below the original 80.648%, at 80.628% and 80.636%. Connector mean physical Dice increased from 73.411% to 73.523% and 73.535%. Neither check lost any previously overlapping photographs.

With the whole warning check, pooled logical Dice rose from 94.292% to 94.377% and 94.356% on pushpins and from 95.831% to 96.034% and 96.046% on connectors. Both products also improved in pooled and mean combined Dice at each seed. The check is a retrospective safeguard. It leaves the underlying problem of learning reliable corrections for narrow regions unresolved. The integrated inspector remains unchanged.
