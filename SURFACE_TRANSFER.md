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

## Two groups of four fits

The [optional reviewer](surface_transfer_vote.py) uses the union of the three predictions within each seed. A pixel must receive votes from at least two distinct seeds to survive. Three networks from one initialization can contribute only one vote. The control applies the same two-vote rule using just the original curved-mark models. That comparison measures the effect of adding both training variants and extra networks. It cannot separate the two effects.

We [saved binary masks](surface_transfer_masks.py) for all 109 photos, using an explicit photo list and storing only nonempty outputs. We fitted seeds 11, 23, 37 and 53 for the additional comparison and refitted seeds 42, 7, 13 and 29. The [vote audit](surface_transfer_vote_report.py) checked each original calibration limit and the overlap and area of every refitted control and variant. All votes are computed on image pixels before loading the annotations.

| Training group | Curve-only control | Mixed vote Dice on 066 | Mixed vote Dice on 069 | Mixed healthy alarms |
|---|---|---:|---:|---:|
| 42, 7, 13, 29 | Located 069 | 85.87% | 88.95% | 0/102 |
| 11, 23, 37, 53 | Located 069 | 84.88% | 89.53% | 0/102 |

Among the additional fits, only the texture-transfer models raised warnings on 066. Three seeds did so. Seed 11 also alerted on healthy box 068, which no other seed supported. Both four-seed votes left the other five missed defects without overlap.

### Five-product replay

We replaced only the earlier [surface agreement](CURVED_CONSENSUS.md) on breakfast boxes. The [recount](surface_transfer_joint.py) uses seed 42 for both the original inspector and boundary model. It checks the stored [joint totals](BOUNDARY_JOINT.md), applies the [conflict correction](JOINT_CONFLICT.md) and reproduces the previous surface agreement totals before evaluating the new masks. The earlier inventory and boundary stages preserve empty decisions. The conflict adjustment changed only a bottle. We therefore add the new box results to the pre-surface totals once, without counting 069 twice.

| Review | Box structural Dice | Box mean per damaged photo | All structural Dice | All mean per damaged photo | Complete physical misses |
|---|---:|---:|---:|---:|---:|
| Previous agreement | 89.4773% | 68.2954% | 88.6802% | 75.3490% | 16/432 |
| Initial mixed vote | 89.5147% | 69.2635% | 88.7034% | 75.5507% | 15/432 |
| Additional mixed vote | 89.5143% | 69.2590% | 88.7032% | 75.5498% | 15/432 |

All 15 pooled thresholds still pass. This is a retrospective replay of recorded upstream results with new predictions on the empty breakfast boxes. The improvement is one additional image. The twelve networks per group increase cost, their selection used development feedback and the two groups share the same photos. No blind evaluation or transfer to a different component family follows from these results.

For new images, fit `SurfaceVote.fit(train, valid, (42, 7, 13, 29))` on the normal arrays. Keep the upstream mask if the fit returns `None`. Otherwise call `model.predict(image, prior)`. Nonempty warnings bypass this optional review. The previous default remains unchanged.

```bash
for pair in "11 42" "23 7" "37 13" "53 29"
do
    read -r first second <<< "$pair"
    python -B -m surface_transfer_masks "$root" "$first" "$second" | cmp - "surface_transfer_masks_$first.txt" || exit 1
done
python -B -m surface_transfer_vote_report "$root"
python -B -m surface_transfer_joint "$root"
python -B -m unittest tests.test_surface_transfer_vote tests.test_surface_transfer tests.test_surface_peers tests.test_curved_consensus tests.test_surface_neighbors tests.test_joint_conflict tests.test_boundary_joint_report
```
