# Can the detector recognize exposed background inside a bag?

A tear can reveal the dark surface behind a transparent bag. Part shadows can look much the same. We trained a small network to recognize background, using stable interior and exterior pixels from normal photographs for supervision. Inputs include color, local brightness and texture. The detector receives no product coordinates or defect labels.

We compared the largest patch classified as background with the patch containing the largest inscribed circle. A long narrow shadow can have a large area and still have a small radius. Each proposal must exceed the corresponding maximum measured across normal training and validation photographs.

## Why this remains an experiment

The table shows retrospective structural Dice in percent at seeds 42 and 7. We used a background confidence cutoff of 0.9 and a nine-pixel dilation kernel. The baseline uses [region and color corrections](REGION_REPAIR.md).

| Rule | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 65.29 | 66.84 |
| Replace every time an unusual area is found | 59.77 | 63.70 |
| Replace every time an unusual radius is found | 61.35 | 65.75 |
| Require radius and outline warnings, protect strong color alarms | 63.99 | 68.25 |
| Also retain the old outline when it was already selected | 65.29 | 69.35 |

The last comparison changed only one photograph at one seed. On damaged bag 003 the previous mask at seed 7 covered 8,690 pixels away from the defect. The new proposal covered 1,724 of the 2,669 affected pixels and marked 1,932 pixels in total. Seed 42 already had a relevant warning. This small number of cases gives little evidence of a general improvement. We kept the experiment separate from the shared inspector.

The comparison uses archived masks summarized as counts. It requires both warnings in the same photograph and does not check their spatial intersection. It approximates equality of two predictions by comparing their areas and overlap counts. Independent agreement on the location of a tear remains untested.

## Reproduce

Use the screw-bag dataset directory for ROOT and an existing directory for OUT. The archive maps seed strings to the area and radius outputs. The last command checks the committed counts.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.background_intrusion_check "$ROOT" "$seed" "$OUT/area-$seed.json.xz"
    python -m normal_parts.background_intrusion_check "$ROOT" "$seed" "$OUT/radius-$seed.json.xz" --compact
done
python -m normal_parts.background_intrusion_results
python -m unittest tests.test_background_intrusion
```

## Follow-up with actual pixel overlap

We refit both sources and measured their intersection and union on every screw-bag test photograph. The [spatial check](normal_parts/spatial_intrusion_results.py) verifies both sets of proposal counts against the earlier archives. It replaces the [refined component prediction](PROPOSAL_DIFFUSION.md) with the union when the intersection covers more than half of the union. This decision uses the two predictions alone.

| Required intersection over union | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Previous prediction | 68.22% | 68.08% |
| Any overlap | 65.75% | 68.35% |
| Above 50% | 68.32% | 70.73% |
| Above 75% | 68.27% | 70.69% |

In photograph 057 both predictions pointed to the same unrelated dark region, but their overlap was only about 27%. The majority rule protected the existing warning. In photograph 003 the proposals agreed on about 90% of their union. At seed 7 this recovered a previously missed tear and accounts for most of the gain. This remains a retrospective comparison on a small number of cases.

```sh
python -m normal_parts.spatial_intrusion_check "$ROOT" "$OUT/spatial.json.xz"
python -m normal_parts.spatial_intrusion_results
python -m unittest tests.test_spatial_intrusion
```
