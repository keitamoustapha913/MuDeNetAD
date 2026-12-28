# Finding the missing length of a short part

On logical bag 094 the initial search followed the neighboring screw, measuring 64 units where a normal short part measures about 57. On bag 098 the rim of a nearby nut looked like part of the shaft. Both mistakes hid the actual shortage.

An exploratory network trained on synthetic surface damage responded strongly to these images but also to healthy reflections. It was excluded. Inspecting its aligned crops showed that the direction and endpoint estimates were wrong before surface scoring began.

## How the check works

1. Reuse the two neural head proposals and the brightness profile learned from aligned healthy objects. Search directions using only the first half of the shorter typical shaft. Exclude directions that run into the other head. On 094 the new endpoint measurements were 40 and 39 in the two runs.
2. Require one measured length to match a normal size. The [partner network](normal_parts/site_span_partner.py), fitted to healthy length pairs, predicts how far the other object should extend. Use the closest learned length to reduce small regression errors. Reject large extrapolations.
3. When the measured end falls well short of both normal sizes, mark the interval up to the predicted end using the [learned shaft width](SITE_TWIN.md). Retain earlier warnings unless they match the original length estimate exactly.
4. For an otherwise unmarked photo with an apparently normal short part, check whether a strong compact detection sits inside its expected tip. Project that object's near edge onto the axis to estimate where the shaft stopped. This recovered bag 098 in seed 42. A compact part beside a genuine full shaft could still cause a false warning.

The search range, head exclusion, two-size assumption, tolerance checks, compact overlap rule and drawing procedure are engineered. The models learn locations, length relationships, profiles and dimensions from healthy images. Test errors informed development.

## Screw-bag replay

Each pair shows seeds 42 and 7. Pooled scores include healthy alarms.

| Configuration | Pooled logical Dice (%) | Mean logical Dice per bag (%) | Complete misses of 137 |
|---|---:|---:|---:|
| [Previous](SITE_RECHECK.md) | 94.73 / 94.69 | 82.93 / 82.87 | 3 / 2 |
| Continuous partner estimate, clipped to tolerance | 94.81 / 94.76 | 86.48 / 86.13 | 1 / 0 |
| Nearest learned length | 94.81 / 94.76 | 86.57 / 86.21 | 1 / 0 |
| Also check for a compact part at the tip | **94.81 / 94.76** | **87.20 / 86.21** | **0 / 0** |

All 16 and 15 changed predictions improved. On 110, Dice rose from zero to 93.79% in both runs. Every logical bag now has some overlap, although some outlines remain incomplete. Healthy and physical damage masks stayed identical. This leaves 7 and 8 complete logical misses across all five products.

## Verification

A second fit of the partner network reproduced its weights and all three output masks on each of 341 bags in both runs. With an empty input mask the check raised no warnings on the 60 healthy validation photos in either run. The replay used fitted upstream models and cached earlier masks for all 341 bags. The five-product summary retains previous counts for the other four products. These retrospective results need independent evaluation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --shortfall
python -m unittest tests.test_site_shortfall
```

Compare `recheck_extra`, `short_partner`, `short_visible` and `short_obstruction`.

## Five-product verification

A separate process fitted the pipeline from the healthy images through this stage and scored all 1,568 photos per seed. The SHA-256 digests of the sorted JSON count dictionaries matched the replay for both seeds. Each record contains the annotated area, intersection and predicted area in pixels. This check compares counts and cannot establish pixel-for-pixel identity of masks with the same counts.

| Seed | SHA-256 of `json.dumps(records[seed, "short_obstruction"], sort_keys=True).encode()` |
|---|---|
| 42 | `4f32cee187520701e2cf409b72b0c3261a1a450b9df47f54277c5bce5e6b50ee` |
| 7 | `3f70c19abe92e7fea3d5aa5be869b2816f2f01dd7adfed5f0ad9d7c4cbdd03c8` |
