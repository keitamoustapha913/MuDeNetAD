# Can learned context replace the material route check?

[The previous correction](RING_EXCHANGE.md) recovered box 039 but required a material route. Applying the same area rule everywhere increased complete structural misses from 53 to 71. A large proposed region can cover the right object and still be a poor replacement for a precise small warning.

## Training a quality estimate

For each normal training photograph, we copy an elliptical patch from one location to another. We know the pasted area and can measure the Dice of a proposed warning against it. We also take the strongest proposal on the unmodified normal photograph and give it a target of zero. The quality network sees the proposal strength, size, disagreement between the two networks and local appearance statistics. Its target is overlap with the simulated patch. A transfer between similar regions can be invisible, and these synthetic scores need not predict overlap on real damage.

We compared two versions of the same patch classifier. The first uses the center patch and its position. The second also sees surrounding material. The position model stays fixed at starts 42 and 7. We preserve the earlier warning when either position model, their average or their pointwise minimum exceeds its own strongest normal validation response. This tests whether the context models contribute evidence unavailable from position alone.

The correction requires an existing warning. Both context pairs must exceed their normal validation strength limits, predict quality above both 0.5 and their normal validation maximum, and pass a size check based on the quality estimate. Their masks must intersect. The first pair supplies the outline. These conditions are engineered. The correction never reads the product identity or route. Earlier stages still use routes.

## Reproduction

Wrap the inspector preceding material revision with `normal_parts.context_gain.ContextGain(prior, train, val)`. The first two reports replay saved predictions. To regenerate, use the commands below from the repository root with the project environment. The reports with file prefixes write the corresponding archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.ring_trust_results
python -m normal_parts.context_gain_results
python -m unittest tests.test_context_gain tests.test_ring_trust
out=$(mktemp -d)
for root in .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle
do
  for seeds in "42 7" "13 31" "1042 1007" "1013 1031"
  do
    set -- $seeds
    python -m normal_parts.ring_trust_check "$root" "$out/${1}_${root##*/}.json" "$1" "$2"
  done
done
python -m normal_parts.ring_trust_results "$out/42_"
python -m normal_parts.context_gain_results "$out/13_" "$out/1042_" "$out/1013_"
```

The first report checks that the original paired proposals and validation strength limits are reproduced exactly. For the other three pairs, the compact archive zeros scores when the proposal did not clear its strength threshold. The live decision intersects the predicted masks directly. In the archived replay we can prove intersection when their two counts of correctly predicted pixels sum to more than the number of marked pixels. Otherwise the replay raises an error and requires direct inspection. The control called `no_control` omits both the position veto and the intersection requirement.

## Why estimated overlap matters

For proposed area P, actual defect area T and overlap I, Dice is 2I/(P+T). Since T is at least I, an exact Dice value q implies I is at least qP/(2−q). We substitute predicted quality into this expression and require the result to exceed the entire old prediction area. With a learned estimate this is a heuristic, not a guaranteed bound. It replaces the fixed double-area test in the default inspector and the replay mode `quality_only`.

The fresh starts exposed a problem with the earlier double-area rule. Connector 046 had 1,736 correctly identified pixels in an area of 1,993. Replacing it with 1,815 correct pixels in an area of 4,184 substantially reduced Dice. The quality-based estimate for this candidate was only 90% of the old area. The other pair estimated 75%. Both therefore preserved the original. For box 039 all four pairs estimated over twice the original area.

## Five-product results

These are retrospective replays of 1,568 photographs using reflection set B and the fresh screw-bag group. The reference is the pipeline before the material revision. The two sets of context starts are A (42, 7, 13, 31) and B (1042, 1007, 1013, 1031). Both use the same normal sampling bank and fixed position control.

| Decision | Changed photos | Structural Dice | Mean per damaged photo | Complete misses | Pooled targets |
|---|---:|---:|---:|---:|---:|
| Before revision | 0 | 86.814% | 67.357% | 53 | 15 |
| A, first pair alone with position veto and double area | 3 | 86.696% | 67.233% | 52 | 13 |
| A, both pairs and double area | 1 | 86.837% | 67.533% | 52 | 15 |
| B, both pairs and double area | 2 | 86.798% | 67.469% | 52 | 15 |
| A, both pairs and estimated overlap | 1 | 86.837% | 67.533% | 52 | 15 |
| B, both pairs and estimated overlap | 1 | 86.835% | 67.526% | 52 | 15 |

Both final comparisons changed only breakfast box 039. A covered 1,057 of 1,090 pixels with 1,692 predicted. B covered 1,083 with 1,868 predicted. A live refit with the original 477-pixel prior area verified the A mask under the initial double-area check. The final decision was verified by replay. Both retained 91.539% logical Dice, 91.120% combined Dice, overlap on all 561 logical cases and 12 alarms on 575 good products. With the first screw-bag group, structural Dice was 86.909% and 86.907% and all 15 targets still passed.

The main advance is eliminating two hand-coded conditions in this correction while retaining the earlier result. We still choose training simulations, classifier inputs, thresholds and agreement rules. The double-area failure on the fresh starts informed the final rule. These starts therefore provide a sensitivity check, not an independent blind test. There is only one successful correction and no demonstrated improvement on a second product.
