# Can the surrounding material correct a misplaced warning?

The [reflection replay](PEAK_CONSENSUS.md) left 28 breakfast boxes with no overlap. Five already had a warning in the wrong place. Adding a detector only when the earlier one was silent could never correct those five.

## Experiment

We sampled 1,024 locations per normal training photo. At each location we measured color and texture in a central square and in a wider square with the center removed. A neural classifier learned to distinguish actual examples from examples with the center measurements exchanged between random samples. A control received only the center and position. Both models used the same samples. Training used no defective images or annotations.

Each model scores a grid at quarter resolution. We sum positive scores in connected regions, retain the strongest and set the threshold to the largest strength observed on normal validation images. The paired decision uses the smaller logit at each location before grouping pixels. The two starts share the training sample bank.

## What failed

On the fresh screw-bag comparison with reflection set B, applying the averaged position model to empty predictions added 20 good-photo alarms. Including surrounding material reduced that to three. Neither recovered any complete misses. Taking the minimum with context added two alarms and still recovered none.

We then tested replacing existing masks. Replacing all eligible warnings with the paired context prediction increased structural misses from 53 to 81 and introduced seven logical misses. Even requiring a proposed area more than twice the old area left 71 physical misses. A larger anomalous region is unreliable evidence across products.

## Where the correction helped

We evaluated the same network on the existing material route. Both archived route assignments select only breakfast boxes. The detector receives the prior route and image without product names or supplied coordinates. We retain the existing warning unless the new region exceeds the validation limit and covers more than twice the earlier area. Empty predictions stay empty.

| Required area relative to old warning | Changed photos | Structural misses | Mean structural Dice per photo | Logical misses |
|---|---:|---:|---:|---:|
| Any | 19 | 52 | 67.384% | 2 |
| Greater than 1× | 3 | 52 | 67.485% | 0 |
| Greater than 2× or 3× | 1 | 52 | 67.533% | 0 |
| Greater than 4× | 0 | 53 | 67.357% | 0 |

Box 039 had 1,090 marked pixels. The earlier warning covered 477 pixels and missed the damage completely. Starts 42 and 7 covered 1,057 marked pixels with 1,692 predicted. Starts 13 and 31 covered 1,083 with 1,772 predicted. Both still overestimate the damaged area. A separate refit using the inference class and archived prior areas reproduced both changes. Prior mask shapes were unnecessary because the decision uses only their areas.

Across 1,568 photos, fresh-group pooled structural Dice rose from 86.814% to 86.837% with both pairs. Mean structural Dice rose from 67.357% to 67.533% and 67.532%. Both retained 12 good-photo alarms, overlap on 561 logical cases and all 15 pooled targets. The first screw-bag group reached 86.909% pooled structural Dice. Only box 039 changed. We replayed earlier stages from counts.

This is a retrospective result. The routing restriction and area factor were selected after inspecting benchmark behavior. Only one product exercises this correction. The global control shows why we still need a learned way to choose between competing masks. The result gives no evidence yet of transfer to unseen products.

## Reproduction

Wrap an existing inspector with `normal_parts.ring_revision.RevisionInspector(prior, train, val)`. The first two reports use the committed archives. The remaining commands regenerate the first pair for all products and the second for the material route. The exchange report with a prefix rewrites its archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.ring_exchange_results
python -m normal_parts.ring_revision_results
python -m unittest tests.test_ring_exchange tests.test_ring_revision
out=$(mktemp -d)
for root in .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle
do
  python -m normal_parts.ring_exchange_check "$root" "$out/${root##*/}.json"
done
python -m normal_parts.ring_exchange_results "$out/"
python -m normal_parts.ring_exchange_check .artifacts/cross/breakfast_box "$out/repeat.json" 13 31
python -m normal_parts.ring_revision_results "$out/repeat.json"
```
