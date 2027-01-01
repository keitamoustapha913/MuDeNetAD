# Finding a break along a wire

The [previous inspector](SHARED_OVERRUN.md) could see one connected shape even where two wire segments overlapped. A short gap or sudden sideways shift could also escape detection. Twelve missed logical cases showed these patterns. We measured the wire along its length so that a short interruption could stand out on its own.

The [new check](normal_parts/shared_breaks.py) aligns the two endpoints, estimates the wire color and measures its width and center along the path. A small neural network practices on artificially narrowed, widened and shifted measurements taken from healthy examples. Healthy validation photos set the warning limit. The check fills in an outline only when the earlier inspector highlighted nothing.

## What changed on the same 312 connector photos?

Pairs show training seeds 42 and 7. A hit means the outline touched at least one annotated pixel. All four methods left all 119 healthy photos clear.

| Method | Logical hits / 108 | Damage hits / 85 | Mean logical Dice per photo | Mean damage Dice per photo |
|---|---:|---:|---:|---:|
| Previous | 91 / 90 | 46 / 46 | 58.231 / 58.099% | 46.539 / 46.043% |
| Simple width rule | 102 / 101 | 56 / 56 | 67.286 / 67.155% | 54.408 / 53.911% |
| Network using width | 99 / 101 | 56 / 56 | 64.834 / 67.228% | 54.684 / 54.187% |
| Network using width and center changes | 103 / 102 | 56 / 55 | 67.784 / 67.666% | 54.193 / 52.684% |

The simple rule captured most of the gain. We favored the last model because logical localization is the first priority. It found one additional logical case per run over the rule, with slightly lower mean damage Dice. The results support measuring local continuity. They give little evidence that neural scoring alone is responsible for the improvement.

Pooled logical Dice reached 87.385 / 87.378%, structural Dice 86.337 / 86.305% and combined Dice 87.327 / 87.319%. Small defects contribute few pixels, so finding them changed the pooled scores only slightly. The geometry, simulated changes and outline rules are engineered. Test failures informed development, so performance on unfamiliar products remains unknown.

## Reproduction

The [report](normal_parts/shared_breaks_report.py) checks eligibility on all five healthy collections. Only connectors qualified. Each run used 96 healthy training photos and 60 healthy validation photos. The other four products retain their archived scores.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_breaks_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_breaks_42.txt) · [Seed 7 report](shared_breaks_7.txt)
