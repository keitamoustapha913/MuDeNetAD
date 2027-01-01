# Can learned local scores replace the size rule?

The [size experiment](CONFLICT_SIZE.md) found nine completely separate alternatives that passed two neural peak checks. Replacing the warning in every case erased eight logical localizations. A peak tells us that one point looks unusual. It says little about how convincing the original warning is.

We [score both masks](region_evidence.py) on the same photograph with each normal-trained context network. Every cell contributes its positive logit weighted by the fraction of that cell covered by the mask. We compare the sum and the average per covered cell. Both networks must prefer the proposed region. Neither option explicitly compares areas. The sum still gives more influence to larger regions. Overlapping regions and empty initial predictions remain unchanged.

## Comparison

The [audit](region_evidence_audit.py) matches every peak-only alternative with the independent [earlier measurements](conflict_size_results.txt). All of these experiments use the seed 42 starting inspector before the inventory and boundary reviews.

| Criterion | Logical photos with overlap | Physical photos with overlap |
|---|---:|---:|
| Peak alone | 553/561 | 415/432 |
| Average evidence | 553/561 | 415/432 |
| Total evidence | 559/561 | 415/432 |
| Existing area safeguard | 561/561 | 415/432 |

All three learned options recovered the same damage on bottle 049. Summing evidence preserved six warnings that averaging lost. Both networks still preferred a completely misplaced region in breakfast box 047 and screw bag 028. Local appearance alone can favor a small unusual patch over a correct warning about inventory. Keep the existing safeguard for the combined inspector. The new comparison is experimental.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md) and [seed 42 archives](BOUNDARY_AFFINITY.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m region_evidence "${roots[@]}" .artifacts/five/completion-42-{0,1,2,3,4}.xz | cmp - region_comparison_results.txt
python -B -m region_evidence_audit region_comparison_results.txt
python -B -m unittest tests.test_region_comparison tests.test_conflict_size tests.test_patch_context
```
