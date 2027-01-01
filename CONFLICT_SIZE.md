# Does a second opinion need to cover more pixels?

The [second opinion](CONTEXT_DISAGREEMENT.md) can replace an existing warning if the two regions have no pixels in common and the alternative is larger. We removed the size condition while keeping both learned context checks fixed. This experiment uses the original seed 42 inspector before inventory and boundary review.

Of 61 alternatives that passed both context checks on photographs with an existing warning, nine were completely separate. Only one was larger. It recovered a bottle defect. The eight smaller or equal alternatives missed every annotated pixel on one breakfast box and seven screw bags. Keeping the size condition preserved all eight useful warnings.

| Replacement rule | Logical overlap | Logical Dice | Physical overlap | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Any separate region | 553/561 | 91.19% | 415/432 | 88.61% | 90.93% |
| Larger separate region | 561/561 | 92.78% | 415/432 | 88.61% | 92.37% |

Both passed all 15 pooled targets. Counting complete misses exposed a difference that pass rates concealed. Size remains a manually chosen safeguard. This retrospective comparison gives no assurance that a larger warning will be more accurate on new data.

Use the [ordered roots](LIVE_INVENTORY.md) and [verified masks](BOUNDARY_AFFINITY.md#reproduction). The check rebuilds selected alternatives and verifies both sets of counts after testing separation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m conflict_size "${roots[@]}" .artifacts/five/completion-42-{0,1,2,3,4}.xz | cmp - conflict_size_results.txt
python -B -m conflict_size_audit conflict_size_results.txt
python -B -m unittest tests.test_conflict_size
```
