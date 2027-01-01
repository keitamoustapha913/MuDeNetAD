# Can an unusual patch be normal elsewhere?

After the [edge review](SHARED_FRAY.md), the [location-dependent model](SHARED_LOCAL_FLOW.md) still accounted for two false alarms per run on healthy screw bags. A patch can look unusual in one position even when similar patches occur elsewhere on healthy products. This matters when parts move freely.

The [new review](normal_parts/shared_portable.py) fits a second normalizing flow on the same 18 color and texture measurements from healthy training photos. It omits location information. We score each warning at three scales, using the raw response and averages over three and five grid cells per side. We divide each peak inside the warning by the corresponding maximum across healthy validation photos.

The live model checks only the mobile inspection route and clears a warning only when it exactly matches the local model's mask and the median relative peak is below 0.8. A different warning with the same area is preserved. The report uses area and annotation overlap to replay the decision. Those counts alone cannot prove mask identity.

## Results on 341 bags

Pairs give seeds 42 and 7. A hit requires some overlap with the annotation.

| Policy | Structural Dice | Structural hits of 82 | Logical hits of 137 | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Previous | 83.00 / 82.44% | 74 / 74 | 112 / 113 | 3 / 5 |
| Clear every matching local warning | 83.25 / 82.94% | 73 / 73 | 112 / 112 | 1 / 3 |
| Require median response at least 1.0 | 83.25 / 82.94% | 73 / 73 | 112 / 112 | 1 / 3 |
| Require median response at least 0.8 | 83.41 / 83.05% | 74 / 74 | 112 / 113 | 1 / 3 |

The selected policy cleared healthy photos 013 and 080 in the first run and 013 and 030 in the second. It also cleared an unrelated 448-pixel warning on logical 036 in the first run. That defect remains missed. No correct pixels were lost or gained. The stricter policy lost structural 020 in the first run and structural 045 and logical 064 in the second. The three-cell average alone matched the selected counts. We chose the threshold with benchmark feedback, so independent evaluation remains necessary.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the candidate records on 341 bags per seed. The other four products use their earlier predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_portable_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_portable_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_portable_report
python -B -m unittest tests.test_shared_portable
```
