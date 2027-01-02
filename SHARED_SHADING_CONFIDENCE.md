# When should the inspector trust a shading warning?

A crease in healthy fruit can look like a cut. The [previous check](SHARED_SURFACE_SHADING.md) multiplied two measurements, the network's shading warning and the fine texture near the mark. That prevented false alarms but missed many artificial cuts. This experiment asks whether examples can teach the inspector how much each clue matters.

## How the comparison works

1. Start with the same shading network and the same automatically located items. Only breakfast boxes qualified in the five collections.
2. On each of 288 items from 96 healthy training photos, simulate one cut and one depression. The generated masks tell us where the damage is.
3. Try 21 weights from zero to one in steps of 0.05. The score is `shading ** weight * texture ** (1 - weight)`. At 0.5 this ranks marks in the same order as the earlier product. For each weight, require a score above every healthy warning in the same item group. Groups without healthy warnings abstain.
4. Choose one weight across groups that maximizes mean Dice on the 576 artificial examples, preferring equal weights in a tie. The network stays frozen. This learns one parameter and leaves the choice of clues and the calibration rule to the designer.
5. Separately test a safeguard. Mirror the item horizontally, run the network again and require an accepted mark that overlaps the original after reversing the reflection. Keep the original outline. All checks skip photos where the earlier inspector already raised an alarm.

Calibration includes healthy training and validation photos. The 372 evaluation edits per run use fresh random draws on 186 validation items. Their unedited backgrounds contributed to calibration. These exercises measure sensitivity to the simulator. The real benchmark also guided development, so neither test establishes blind generalization.

## What happened on real products?

The learned weights were 0.60 and 0.85 for seeds 42 and 7. Both favored the network more than the fixed rule did. Both kept the same outline on damaged box 059 and found no additional damaged boxes. The first run also flagged healthy box 065. The second flagged healthy boxes 003 and 057. Mirroring suppressed the warning on 065, but both false alarms in the second run survived.

| Check | Damaged boxes found out of 90 | Healthy boxes flagged out of 102 | Pooled structural Dice |
|---|---:|---:|---:|
| Current calibrated rule | 82 / 80 | 1 / 1 | 89.093 / 88.966% |
| Learned weight | 82 / 80 | 2 / 3 | 89.090 / 88.896% |
| Learned weight with reflection | 82 / 80 | 1 / 3 | 89.093 / 88.896% |

**Keep the calibrated rule.** Allowing more shading warnings alone failed to recover any of the 8 / 10 remaining misses. We checked the proposed marks before applying any confidence threshold. In the first run, marks overlapped 6 of 8 missed defects. The other two lay outside the inspected crops. In the second run, only 2 of 10 had an overlapping proposal. Three were outside the crops, four were inside but had no matching proposal, and an earlier incorrect warning prevented the remaining check. Only boxes 066 and 069 had matching proposals in both runs. Improving the consistency of the proposed marks is a higher priority than further changes to this weight.

## Artificial damage

| Check | Cuts found out of 186 | Depressions found out of 186 | Total found out of 372 |
|---|---:|---:|---:|
| Current calibrated rule | 98 / 105 | 115 / 118 | 213 / 223 |
| Learned weight | 128 / 159 | 126 / 160 | 254 / 319 |
| Learned weight with reflection | 127 / 159 | 124 / 159 | 251 / 318 |

The learned weight found 41 / 96 more simulated defects. Mean Dice improved for both kinds of edit in both runs. The difference between simulated and real outcomes shows why the exercises alone cannot justify a change.

## Verification

We reused saved upstream masks and fitted shading networks and verified that all 550 calibrated box masks matched the previous study. We independently checked the missed photos using both cached scores and fresh predictions. The other four products kept their previous results.

The [report](shared_shading_confidence.txt) uses the [previous column definitions](SHARED_SURFACE_SHADING.md#verification-and-reproduction). Each miss row lists the photo number, whether an earlier warning prevented review, crops containing damage, total proposed marks and marks touching damage. These overlap counts are computed only after prediction.

To regenerate from the five datasets, including the earlier stages, run the following from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_shading_report --compare "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} >"$tmp/$seed.out" 2>"$tmp/$seed.log"
  grep ' breakfast_box ' "$tmp/$seed.out" >>"$tmp/results"
  grep -E '^[0-9]+ breakfast_box (tear|pit) ' "$tmp/$seed.log" >>"$tmp/results"
done
grep -hE '^[0-9]+ breakfast_box miss ' "$tmp/"{42,7}.log >>"$tmp/results"
diff -u shared_shading_confidence.txt "$tmp/results"
```
