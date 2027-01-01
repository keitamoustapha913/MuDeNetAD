# Do matched healthy components reveal damage on moving fruit?

The [material likelihood experiment](MATERIAL_LIKELIHOOD.md) produced no candidate overlapping any of the seven breakfast-box misses. Six were on moving fruit and one was outside that surface. At seed 42 the existing [surface finder](SITE_MOVING_SURFACE.md) placed a crop over every annotated pixel of the six fruit defects. This lets us measure whether comparing similar components helps the network decide which details are abnormal.

## A controlled comparison

We reuse the automatically estimated surface, centers and component radius. The [comparison model](surface_peers.py) reduces each component to 48 by 48 pixels. It describes the central 36 by 36 pixels by a six by six grid of average colors. A query retrieves the eight closest views in squared color distance among healthy training crops and their quarter turns. Several views may represent the same crop. During training we exclude every crop from the query's source photograph, including all rotations. Retrieval uses the altered query, avoiding access to a clean copy of the input at prediction time.

Three extra channels describe each pixel's color difference from its matched mean, divided by the matched standard deviation plus 12 intensity levels. The control zeros those channels. Both networks see identical [simulated curved marks](SITE_CURVED.md), inputs apart from those three channels, initial weights and minibatch order. The control uses ten input channels, so its initial weights differ from the earlier seven-channel study.

The strongest smoothed response on clean training and validation crops sets the alarm limit for each network separately. The [checker](surface_peers_check.py) evaluates the same 102 healthy boxes and seven boxes with missed physical defects from the two [starting inspectors](PAIRED_LIVE.md). For diagnosis it also records what would happen if every crop supplied an outline. No annotation enters training or inference.

| Seed | Radius | Training / validation crops | Control alarms on healthy boxes | Control correctly located | Matched alarms on healthy boxes | Matched correctly located | Matched Dice on 069 |
|---|---:|---:|---:|---|---:|---|---:|
| 42 | 64 | 1051 / 186 | 2 | 066, 069 | 0 | 069 | 86.07% |
| 7 | 64 | 1051 / 186 | 0 | 069 | 0 | 069 | 87.17% |
| 13 | 56 | 1071 / 186 | 0 | None | 0 | 069 | 72.65% |
| 29 | 56 | 1068 / 187 | 0 | None | 0 | 069 | 78.90% |

The matched model found 069 at all four initializations, including the two where [the earlier agreement procedure](CURVED_CONSENSUS.md) lost it. The control also located 066 at seed 42 with 81.86% Dice but raised two healthy alarms. This is a tradeoff on a small development subset. The same 069 already contributed to the optional five-product result. These repetitions do not increase that result or demonstrate recovery of four different defects.

Without the alarm gate, the matched models put at least one correct pixel on five or six of seven defects each. That measurement includes outlines on all detected components, including healthy ones. It is an upper bound on the number of cases reachable by selecting from those outlines.

## Reproduction

Use the vision environment and the same [ordered roots](LIVE_INVENTORY.md). The [audit](surface_peers_report.py) verifies coverage and containment, then lists healthy cases, false alarms, ungated overlap count, accepted defect counts and each defect's strongest response relative to the limit with its ungated overlap. A photograph's strongest response may belong to a different component.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/breakfast_box
for seed in 42 7 13 29
do
    python -B -m surface_peers_check "$root" "$seed" | cmp - "surface_peers_$seed.txt" || exit 1
done
python -B -m surface_peers_report
python -B -m unittest tests.test_surface_peers tests.test_curved_consensus tests.test_surface_neighbors
```

## Four new initializations and a second calibration

The [single-image reviewer](surface_peers_live.py) fits from healthy training and validation arrays. Call `PeerReview.fit(train, valid, seed)` and keep the original mask if the result is `None`. Otherwise `model.predict(image, prior)` preserves existing warnings and applies the matched network only when the original mask is empty. This experimental review depends on the earlier detector finding a moving surface. Transfer to other types of parts is unproven.

We refitted the four original seeds and added seeds 11, 23, 37 and 53. The [live audit](surface_peers_live_report.py) checked that all original limits and alarm counts per photo reproduced. We also tried subtracting the mean clean response of the 32 nearest rotated training views from each crop's peak before calibration. The adjusted threshold is the largest adjusted healthy training or validation response. Both versions use the same predicted outlines.

| Additional seed | Dice on 069 | Other defective photos located | Healthy alarms |
|---|---:|---:|---:|
| 11 | 87.55% | 0/6 | 0/102 |
| 23 | 86.76% | 0/6 | 0/102 |
| 37 | 86.43% | 0/6 | 0/102 |
| 53 | 87.99% | 0/6 | 0/102 |

Both calibrations made identical decisions in all eight fits. The network repeatedly identified the same damage while leaving six cases unresolved. These are repeated measurements on the same photographs. No new product or blind evaluation is implied. The default uses the simpler global limit.

```bash
for pair in "42 11" "7 23" "13 37" "29 53"
do
    read -r first second <<< "$pair"
    python -B -m surface_peers_live "$root" "$first" "$second" | cmp - "surface_peers_live_$first.txt" || exit 1
done
python -B -m surface_peers_live_report
```
