# Does a proposed defect resemble a patch from a good product?

The [whole-image search](CANOPY.md) produced useful outlines on several missed defects. Its strongest responses often came from ordinary edges. We tested the same nearest-neighbor comparison for every product without giving it component coordinates.

## What the inspector compares

For each product, refit the plain and position-aware networks on one in four good training photos. Keep every eighth sampled training location from the existing bank, or 128 per sampled photo. This retains examples from each training image. The search compares a query with every retained patch for that product. It does not require the query and its reference to occupy the same image coordinates.

Compare two feature spaces. The first is the network input standardized using training statistics. The second is the output of the last hidden layer, after the second activation. For each of the five strongest positive regions per network, take at most 16 positions evenly spaced through its row-major list of pixels. Measure the Euclidean distance from each to the closest training example. Different points may match different examples.

For each feature space, score a proposal by either its mean distance or its largest distance. Divide each score by its maximum on good validation photos for the same product and network. Also measure the largest intersection over union between that proposal and any of the other network's proposals on the four-pixel sampling grid. The two networks share training data, so agreement is corroboration from related models.

An alarm can fill only an empty prediction. Rank eligible regions by normalized distance and return the strongest region above threshold, using the existing four-pixel outline expansion. Test no agreement requirement, a minimum overlap of 25%, and the same overlap with a 20% distance margin. The archive stores distances rounded to five decimal places, as used for decisions. Annotations are used only to count overlap after proposing regions.

## Reproduce

Run from the repository root in the vision environment. The first two commands use the stored results. The remaining commands refit all models and refresh the comparison.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.exemplar_results
python -m unittest tests.test_exemplar
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
folder=$(mktemp -d)
python -m normal_parts.exemplar_check "$folder" "${roots[@]}"
python -m normal_parts.exemplar_results "$folder"
```

## Joint decision retained for the benchmark

Consider both scans together and require at least 50% intersection over union with a proposal from the other scan. For each eligible region take the larger of the two normalized **neural** distances, mean and maximum. Accept only the strongest region above 1.4 times its corresponding normal maximum. Ties favor the plain scan and then the earlier candidate. The same procedure runs on all products. Use `exemplar.learn` with every fourth good training photo and all normal validation photos, then `exemplar.combined` with the previous prediction.

| Outcome | Run A | Run B |
|---|---:|---:|
| Newly reached connector photo | 045 | 013 |
| Marked pixels | 764 | 1,572 |
| Predicted pixels | 398 | 644 |
| Overlap | 207 | 644 |
| Dice on that photo | 35.63% | 58.12% |
| Mean structural Dice on connectors before | 69.52% | 67.61% |
| Mean structural Dice on connectors after | 69.94% | 68.29% |
| Physical misses across all five before | 49 | 50 |
| Physical misses across all five after | 48 | 49 |
| Good-photo alarms before and after | 2 | 2 |

Only one previously empty prediction changed in each run. A used a high maximum neural distance in the spatial scan. B used a high mean neural distance in the plain scan. At the same settings, the standardized input features alone recovered only the second case. Both outlines are partial. The distinct recovered photos show that a repeatable aggregate gain can conceal differences in individual predictions.

**The decision rule was selected after examining benchmark results.** At a distance margin of 1.2 and overlap of 50%, each run added a false alarm and B reached another connector. At 1.5 neither run gained a detection. Raising the overlap requirement from 50% to 60% at 1.4 preserved both gains. Lowering it to 25% added a misplaced prediction on a damaged box in A. The narrow margin makes blind testing especially important.

## Verification

The [repeatability check](CANOPY.md) motivated using explicit gradient operations for the entire new stage, both training and inference. For every regenerated test proposal, recompute its pixel intersection and area after scoring. Store replacements where these counts differ from the earlier whole-image archive. The replay uses the original counts only where they agree. A second full connector fit and evaluation produced byte-identical result files for each seed on this CPU. This checks repeated same-seed behavior, not agreement between seeds or transfer to new products.
