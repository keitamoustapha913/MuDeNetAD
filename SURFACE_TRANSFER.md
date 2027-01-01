# Can different simulated damage reveal missed regions?

[Matching healthy components](SURFACE_PEERS.md) repeatedly found damage on breakfast box 069. On several other damaged photos the ungated outlines reached the defect but the signal was too weak to beat healthy details. The training exercise used dark curved marks. We asked whether changing the appearance of the simulated defects could improve this separation.

## Matched training experiments

The [simulation](surface_transfer.py) retains every original clean example and the original curved mark on even-indexed crops. On odd-indexed crops with a mark we substitute a compact region with a rough outline. The two alternatives have identical outlines and labels.

- The dent uses a directional shadow and intensity variation inside the region.
- The texture transfer copies a high-contrast detail from another healthy training photograph. We subtract the donor's local mean and overlay the detail on a slightly darker, smoothed version of the recipient.

All three versions have the same healthy crops, network initialization, retrieval procedure, optimization steps and minibatch order within each seed. The altered image determines which healthy views are retrieved. Each model calibrates its own strongest permitted response on healthy training and validation crops. The [checker](surface_transfer_check.py) runs on the same 102 healthy and seven damaged boxes left empty by the earlier inspectors. The [audit](surface_transfer_report.py) verifies the original threshold, peak scores and pixel counts for the curved control on every image.

## Single-model results

Entries show the defective photograph and its Dice percentage. The last column counts healthy alarms in control, dent and texture order.

| Seed | Original curve | Curve and dent | Curve and transferred texture | Healthy alarms |
|---|---|---|---|---|
| 42 | 069 at 86.07 | 069 at 87.65 | 066 at 84.05, 069 at 86.04 | 0 / 0 / 1 |
| 7 | 069 at 87.17 | 066 at 87.46, 069 at 89.49 | 066 at 86.41, 069 at 87.55 | 0 / 0 / 0 |
| 13 | 069 at 72.65 | None | None | 0 / 0 / 0 |
| 29 | 069 at 78.90 | 066 at 77.32, 069 at 84.20 | 066 at 80.88 | 0 / 0 / 0 |

Neither modification was consistently better on its own. Both helped on 066, which none of the matched controls located. The original model remained the most reliable on 069. To test whether these strengths can be combined, we kept the same calibration and required spatial agreement across different training seeds. This choice followed inspection of the four rows above.

## Reproduction

Use the vision environment with the existing breakfast box collection. The final dictionary in each audit row reports how many healthy photos reached at least the same peak as each defective photo. These ranks do not enter inference.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/breakfast_box
for seed in 42 7 13 29
do
    python -B -m surface_transfer_check "$root" "$seed" | cmp - "surface_transfer_$seed.txt" || exit 1
done
python -B -m surface_transfer_report
python -B -m unittest tests.test_surface_transfer tests.test_surface_peers tests.test_curved_consensus tests.test_surface_neighbors
```
