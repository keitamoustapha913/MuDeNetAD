# Can a familiar patch rule out a false alarm?

The earlier [position check](PEAK_DISCRIMINATOR.md) recovered damage on connector 044 but flagged 15 healthy products. An unusual color at a particular location can be normal when a part moves. We tested whether a similar patch elsewhere in the image or at the same location in healthy training photographs would explain an extreme response.

The [comparison](peak_counterpart.py) uses a nine by nine tile patch around each of the eight strongest local peaks. Each tile spans three image pixels per side. We use root mean squared distance in brightness and two color differences. The peer score compares with every nonoverlapping window in the current photo. The reference score uses the closest training photo at the same location. The joint score uses the smaller distance.

Each distance multiplies the existing position response. Exceeding the largest corresponding score on normal validation images is an additional condition for retaining a position peak. This can only reject candidates. The [evaluation](peak_counterpart_check.py) checks the original position threshold and the counts for every original proposal against the previous experiment. Annotations enter after mask generation. We inspected the union of 593 empty predictions from both runs and left all nonempty predictions untouched.

## Results

The [saved proposals](peak_counterpart_results.txt) recovered the same connector defect in every variant. Each pair below gives seed 42 then 7 for the original inspector. The comparison itself is deterministic and uses the same proposals for both.

| Check | Healthy alarms | Physical overlap out of 432 | Pooled physical Dice | Pooled targets passed |
|---|---:|---:|---:|---:|
| Original inspector | 0 | 414 / 413 | 88.579 / 88.600 | 15 / 15 |
| Position | 15 | 415 / 414 | 87.827 / 87.845 | 13 / 14 |
| Reference | 7 | 415 / 414 | 88.259 / 88.279 | 14 / 15 |
| Peer or joint | 5 | 415 / 414 | 88.404 / 88.425 | 14 / 15 |

The peer check retained healthy warnings on two connectors, two bottles and one bag. Mean physical Dice on defective images rose from 74.923% to 75.079% and from 74.786% to 74.942%. This mean excludes healthy images. The pooled loss shows why the new check remains experimental. A veto also cannot recover any case with no initial position peak above threshold.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m peak_counterpart_check "${roots[4]}" "${roots[3]}" "${roots[@]:0:3}" | cmp - peak_counterpart_results.txt
python -B -m peak_discriminator_audit --counterpart peak_counterpart_results.txt paired_fresh_{42,7}.txt
python -B -m unittest tests.test_peak_counterpart tests.test_peak_discriminator tests.test_peak_transfer
```
