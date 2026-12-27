# Did the boundary move, or did the ingredients mix?

The earlier breakfast-box detector sometimes marked half a compartment when ingredients were scattered throughout it. On other boxes it marked the whole fruit compartment for one small defect. These two errors called for different corrections.

## Learning where the boundary belongs

The [material classifier](INTRUDER.md) estimates which region each patch resembles. For each compartment with two learned materials, we find the direction separating their typical positions. We try every possible dividing line along this direction. Each patch votes against lines that put it on the wrong side.

Normal validation boxes give a range of positions and disagreement scores. If a line still separates the materials well but its position has shifted, we mark the strip between the expected and observed positions. If no line explains the arrangement and both materials are present, the detector can mark the entire compartment. This check requires enough foreground to avoid mistaking an empty compartment for a mixture.

## Learning what local damage looks like

We train a small neural network to distinguish normal patch measurements from artificially altered ones. Training changes color and texture measurements at two scales or moves them to a different position. The model learns from measurements on good products. It receives no defect masks.

The detector finds connected areas with unusually high scores. A previous whole-region warning can be narrowed to one of these areas. If the region has varied contents, we also consider the pixels assigned to that material by the classifier. An additional check finds colored material outside the area occupied in any normal training photo.

The choice among these masks uses manually selected thresholds. For replay and inference, a unique match between the predicted pixel count and the size of a learned region is used as a proxy for a whole-region warning. An unrelated mask of the same size could be confused with that region. Ambiguous size matches skip that step.

## Breakfast-box results

| Measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Logical Dice | 82.30% → 87.90% | 81.14% → 85.78% |
| Structural Dice | 51.53% → 81.12% | 47.32% → 74.89% |
| Combined Dice | 74.13% → 86.56% | 72.53% → 84.71% |
| Mean structural Dice per damaged photo | 17.17% → 29.69% | 17.34% → 27.00% |
| Complete physical misses out of 90 | 55 → 53 | 55 → 55 |
| Complete logical misses out of 83 | 4 → 4 | 4 → 4 |
| Good-photo alarms | 2 → 2 | 2 → 2 |

The boundary check alone reached 77.59% and 75.59% combined Dice. Local refinement of undivided regions alone reached 77.80% and 76.00%. Together these reached 81.45% and 79.23%. The selected version also uses material membership, evidence outside the usual footprint and local warnings in subdivided regions.

Large defects dominate these improvements. For example, on photo 078 at seed 42 the detector covered 105,469 of 105,652 damaged pixels, up from 59,294. On photo 073 local refinement lost all overlap with a defect that a broad warning previously covered. The remaining small defects deserve separate evaluation.

## Reproduction

Run `python -m normal_parts.dispersion_results` for the archived comparison. To repeat training, create an empty output directory and run the commands below.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.dispersion_check .artifacts/cross/breakfast_box OUTPUT_DIR
python -m normal_parts.dispersion_results OUTPUT_DIR
```

The evaluator verifies learned subdivisions against the earlier five-product search. Only breakfast boxes qualified for this stage. Two separate fits produced byte-identical compressed reports for both seeds. The five-product replay retains [prior results](TRACK_RESIDUAL.md) elsewhere. This is a retrospective benchmark, with test failures used during development. A blind evaluation remains necessary.
