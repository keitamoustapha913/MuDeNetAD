# Keeping component identities separate across reflections

In logical screw bag 052 the detector saw three distinct heads in each of four views. Their confidence ranking changed between reflections. The [previous selector](SITE_PROFILE_INTERFERENCE.md) matched the two strongest candidates and picked a third independently. At seed 42 the selected centers ended up within seven pixels of one another. The warning disappeared despite three separate objects being visible.

## Assign all candidates together

The [joint matcher](normal_parts/site_joint_profiles.py) reuses the four observations from the trained detector. The third detection must score above the strongest third detection in healthy validation. We preserve prior compact inventory decisions.

1. Undo each reflection. Compare all six ways to assign the three candidates to the first view. Choose the assignment with the smallest total distance between attachment points. Each observation can serve only one identity.
2. Require at least three views to agree on the length class of each component. Use the same length tolerance as the earlier direction review. Both normal classes must be represented.
3. Compare both ends of each median segment in both orientations. Reject candidates that describe the same segment in reverse. This matters on healthy photos 014, 058 and 073, where repeated measurements could otherwise appear to be a third component.
4. For each copy of the repeated class, project the healthy silhouette from each agreeing view. Keep pixels supported by at least half the agreeing views. Keep an existing outline if it already covers at least half of each copy.

The detectors and typical lengths come from healthy photos. The matching rule, confidence requirements and two-length inventory assumption are engineered. This experiment adds no new neural training.

## Controls

A single reflection reverses the order of the two edges of a strip. Taking median coordinates without restoring that order produced a thin outline on 052 at seed 42. Dice was 65.30%. Restoring edge order raised it to 89.09%. Combining projected outlines instead yielded 91.69%.

Replacing eligible outlines before the later component reviews raised mean logical Dice per bag from 79.689% to 80.677% at seed 42 but lowered it from 81.316% to 81.280% at seed 7. We then tested whether both copies were already covered before replacing the final component prediction. These choices used feedback from benchmark failures.

## Final replay

We replayed all 341 bags in both runs using cached upstream observations and models. We regenerated reflected observations for all 34 eligible photo and seed combinations. Direct and cached proposals agreed on all 34. Only two images changed in predicted pixel count or overlap, both at seed 42. The color, coating, edge, faint part, insert, gap and tint reviews retained both new predictions. Equal counts elsewhere cannot prove identical masks.

| Logical photo | Prior Dice | New Dice | Predicted pixels | Annotated pixels | Overlap |
|---|---:|---:|---:|---:|---:|
| 052 | 0% | 91.69% | 8,893 | 9,933 | 8,631 |
| 060 | 46.64% | 86.69% | 7,307 | 7,368 | 6,361 |

Pairs below show seeds 42 and 7. We substituted the changed counts into the earlier five-product replay. These are retrospective estimates pending a fresh fit.

| Measure | Before | Joint matching |
|---|---:|---:|
| Logical bags with overlap out of 137 | 136 / 137 | 137 / 137 |
| Mean logical Dice per defective bag | 79.689 / 81.316% | 80.650 / 81.316% |
| Mean combined Dice per defective bag | 79.657 / 80.432% | 80.259 / 80.432% |
| Five-product logical Dice, pooled | 90.492 / 90.086% | 90.522 / 90.086% |
| Five-product combined Dice, pooled | 90.175 / 89.720% | 90.203 / 89.720% |
| Mean combined Dice per defective photo across all products | 74.915 / 74.529% | 75.047 / 74.529% |

Any overlap can be small. For example, the second run still marked only 2,364 of 7,368 annotated pixels on 060. Across the five products the first run overlaps all 561 logical cases. The second still misses breakfast boxes 056 and 074. Structural overlap remains 364 and 361 out of 432.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction). Compare against the same command with `--profile-interference`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --joint-profiles "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

## Fresh verification

A fresh `--joint-profiles` run on all 1,568 photographs completed successfully. It reproduced the reported pooled logical Dice of 90.522 / 90.086%, pooled structural Dice of 87.329 / 86.466%, pooled combined Dice of 90.203 / 89.720% and per-photo combined means of 75.047 / 74.529%. The screw bag means also matched at 80.650 / 81.316% logical and 80.259 / 80.432% combined. Neither run flagged a healthy photo. This confirms aggregate scores for this checkpoint only. The later crop, material boundary, connector and single-part experiments are separate.
