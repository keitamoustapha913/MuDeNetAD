# Finding small marks on an otherwise familiar part

The [boundary study](SHARED_PART_BOUNDARY.md) improved the shape of existing warnings but missed 23 / 22 of the 85 damaged connectors. A local mark can leave a part's size and overall color almost unchanged. We tested whether small neighborhoods could reveal damage that the whole-part checks missed.

## What the network learns

The pair search examined healthy photos from all five collections. Only connectors qualified. The existing texture network found the two main parts. We aligned them to the same orientation, flipped the opposite view and sampled each part on a 48 by 48 grid. We used the first 96 healthy training photos, which produced 192 / 188 aligned crops. We skip photos where the detector cannot identify a pair.

For each grid point the model measures the average and standard deviation of each color channel in a seven by seven window. Its other two inputs are the position within the aligned part. A network with two hidden layers of 64 units learns to distinguish these eight measurements from altered copies. We add random noise after standardization and give half the copies positions sampled from other healthy neighborhoods. This practice task needs no defect labels.

We average the network output over three by three neighborhoods. A second check looks for white highlights by averaging the weakest of the three color channels over the same neighborhood. The largest healthy response sets the alarm limit for each check. Calibration used 60 validation photos and the remaining 264 healthy training photos, producing 646 aligned crops per run. Each alarm grows through connected locations above half the network limit or 85% of the brightness limit. The earlier inspector keeps priority whenever it has already highlighted something.

## What changed?

The [report](shared_part_patch_results.txt) compares seeds 42 and 7 on the same 312 connector photos. A hit means at least one correctly highlighted pixel. The averages below include missed damage.

| Method | Damage hits of 85 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|
| Previous warnings | 62 / 63 | 52.031 / 51.754% | 86.288 / 85.234% |
| Neural check alone | 63 / 65 | 52.844 / 53.475% | 86.306 / 85.368% |
| Brightness alone | 64 / 64 | 52.564 / 52.009% | 86.397 / 85.277% |
| Both checks, saved as union | **65 / 66** | **53.378 / 53.730%** | **86.416 / 85.410%** |
| Both with position adjustment | 65 / 66 | 53.397 / 53.952% | 86.401 / 85.460% |

The adjustment subtracts half the highest training score at each position before calibration. It also put a warning entirely outside the defect on photo 006 in seed 42. We kept the simpler union. Every healthy and logical prediction stayed unchanged. Healthy alarms remained 0 / 2 of 119, logical hits 108 / 108 of 108, pooled logical Dice 91.390 / 91.402% and pooled combined Dice 91.115 / 91.092%.

| Damaged photo | Annotated pixels | Correct / predicted, seed 42 | Correct / predicted, seed 7 |
|---|---:|---:|---:|
| 013 | 1,572 | 209 / 209 | 191 / 191 |
| 022 | 2,308 | 283 / 283 | Miss |
| 033 | 865 | Miss | 521 / 542 |
| 036 | 190 | 139 / 212 | 157 / 245 |

The brightness check found 013 and 022. It marked only a small portion of each defect. The neural check found 033 and 036. Both runs still missed at least 19 damaged connectors. The results are retrospective. Test failures informed the choice of features, neighborhood sizes and thresholds. The main five-product inspector is unchanged.

## Verification

A separate run using previously extracted crops reproduced the connector report and both compressed mask files byte for byte. Comparing all saved predictions against the previous study found exactly three changed masks in each run, all previously blank. The scoring code processes at most 16 crops per batch. We used a virtual memory limit of 2,700,000 KiB for the Linux replay.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
(ulimit -v 2700000 && .artifacts/vision/bin/python -B -m normal_parts.shared_part_patch_report "$out" "${roots[@]}") > "$out/replay.txt"
diff -u shared_part_patch_results.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_part_patch_splicing_connectors_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_part_patch
```
