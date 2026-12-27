# Is a small part broken, missing or extra?

A damaged washer in structural photo 032 caused a 139,557-pixel warning at seed 7. The actual damage covered 654 pixels. Enough of the rim remained to locate the part, but the earlier inventory check treated it as missing. At seed 42 the same photo received no warning.

## Learning the outline and quantity

We used the collection selected by the [moving motif study](MOTIF_SPACE.md). The detector aligned patches around recurring points in good photographs, averaged reflected and rotated copies of their median template, then searched for that appearance at full resolution. It found four recurring parts. The median brightness profile had a bright band with estimated boundaries 14.28 and 23.46 pixels from the center.

* For damage, we artificially erase sections of the normal profiles. A [convolutional network](normal_parts/mobile_sector.py) learns which angles have lost material. We require a matching template, an unusually long continuous stretch of low contrast and enough surviving material. A local warning can replace a broad inventory alarm only when at least a third of the outline appears damaged.
* For extra parts, [CountNet](normal_parts/nested.py) groups the profiles while rewarding stable counts across good bags. Both runs learned two types with two of each. The observed counts matched in 59 of 60 validation photos. If an extra part resembles familiar examples, the model marks all candidates of the overrepresented type. If the extra part looks unfamiliar, only a strong template match can trigger a warning for that part alone.

The template search, radial sampling, synthetic damage and decision rules incorporate hand-designed assumptions. Training used good products and calibration used good validation images. Benchmark failures guided the design, so the results are retrospective.

## What changed?

The pairs show seeds 42 and 7. Each individual check starts from the [paired length detector](MOBILE_EXTENT.md).

| Screw-bag experiment | Logical Dice | Structural Dice | Logical misses of 137 | Physical misses of 82 | Good alarms |
|---|---:|---:|---:|---:|---:|
| Previous | 87.56% / 87.65% | 42.90% / 27.61% | 22 / 20 | 48 / 47 | 0 / 0 |
| Neural gap score alone | 68.87% / 69.44% | 42.73% / 42.25% | 22 / 20 | 43 / 44 | 4 / 5 |
| Confirm gaps against surviving material | 87.56% / 87.65% | 43.82% / 43.48% | 22 / 20 | 42 / 42 | 0 / 0 |
| Extra type without appearance check | 87.97% / 89.00% | 42.47% / 27.58% | 13 / 14 | 47 / 46 | 0 / 0 |
| Extra type with appearance check | 88.00% / 89.02% | 43.38% / 27.94% | 13 / 14 | 47 / 46 | 0 / 0 |
| Both confirmed checks | 88.00% / 89.02% | 44.29% / 43.94% | 13 / 14 | 41 / 41 | 0 / 0 |

On photo 032 the new prediction covered 549 and 557 defective pixels and included 14 healthy pixels in each run. Correcting this single oversized warning explains much of the second run's pooled gain. On structural photo 039 narrowing the warning lost useful coverage. Only 288 of the 1,397 defective pixels remained covered at seed 42, down from 875.

Mean logical Dice per logical bag rose from 65.66% and 65.82% to 73.14% and 73.17%. Mean structural Dice per damaged bag rose from 26.08% and 25.84% to 33.15% and 33.04%. Torn packaging, damaged threads and unusual foreign objects still need attention. See the [five-product comparison](FIVE_PRODUCT_PROGRESS.md).

## Reproduction

Run `python -m normal_parts.motif_damage_results` to replay the archived measurements. To refit the new stage in the project environment, run these commands from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.motif_damage_check .artifacts/cross/screw_bag "$folder" "$seed"
done
python -m normal_parts.motif_damage_results "$folder"
```

Refitting the networks using independently extracted and cached normal profiles reproduced the full fit's compressed report at each seed. Earlier predictions come from saved counts. Reports capture scores and overlaps and cannot establish pixel-by-pixel identity.
