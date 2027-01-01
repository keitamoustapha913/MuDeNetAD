# Which parts should be marked when there are too many?

A bag contains three visually similar parts where two are expected. From a single photo we cannot tell which one was added last. The [substitution detector](SHARED_SUBTYPES.md) deliberately abstained when the next candidate was stronger than any corresponding extra match in healthy references. That left a distinct set of mistakes uncovered.

## Learning the outlines

We collect crops at the original resolution around the centers found in 96 healthy training images. The learned subgroup assignment puts each crop in one of two sets. The median crop for a set suppresses temporary reflections and nearby objects. We measure the brightness difference from its border and use Otsu's method to separate the typical part from its surroundings. This estimates a shape without a supplied outline.

At inspection time we keep the earlier threshold on extra matches. The directional verifier checks whether the candidate identities look reliable. We compare each group's count with its learned expectation. For each member of an overrepresented group we align the corresponding median crop locally and mark its estimated shape. The result is added to the previous prediction.

## Controls

* **Unfiltered** marks the overrepresented group without verifying its identity from different directions.
* **Weakest** marks matches ranked after the normal count.
* **All** marks every candidate in the set.
* **Coarse** marks the overrepresented group at the original estimated centers.
* **Group** refines those centers by matching the full resolution reference.

The last four methods share the same directional check. This comparison uses the same learned detector and the same test photos throughout.

## Results on screw bags

Pairs give seeds 42 and 7. A hit requires at least one overlapping pixel.

| Method | Logical hits / 137 | Mean logical Dice per photo | Pooled logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 39 / 38 | 20.595 / 19.980% | 62.306 / 61.219% | 58.083 / 58.091% |
| Unfiltered | 51 / 51 | 27.787 / 27.801% | 62.693 / 61.647% | 58.451 / 58.502% |
| Weakest | 48 / 48 | 23.290 / 22.994% | 62.404 / 61.331% | 58.177 / 58.199% |
| All | 49 / 49 | 25.531 / 25.389% | 62.551 / 61.493% | 58.326 / 58.363% |
| Coarse | 49 / 49 | 26.804 / 26.786% | 62.645 / 61.596% | 58.405 / 58.453% |
| Group | 49 / 49 | 27.019 / 27.032% | 62.663 / 61.616% | 58.422 / 58.472% |

The unfiltered control scored highest. Reviewing the extra hits revealed two misleading explanations. In logical photo 028, a detection overlapped another part near a screw. In damaged photo 072, a damaged item was counted as an extra. Both produced overlap despite unreliable inventory reasoning. The directional check also rejected a genuine surplus in photo 057. We retained the verified group method for the inventory experiment and report the cost above.

Structural Dice stayed at 9.674 / 10.328% for the verified methods. Unfiltered reached 9.823 / 10.527%. All methods flagged one of 122 healthy images. The verified group method still missed 88 logical photos. The improvement on individual photos is larger than the pooled change because these parts cover relatively few pixels.

These results are retrospective. The shape extraction and surplus rule are engineered. Both rely on the learned centers and inferred group identities. Only screw bags qualified. The remaining four collections reuse their previous scores after refitting eligibility.

## Reproduction

Run from the repository root. Replace verify with write to generate reports.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_extras_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_extras
```

Rows give seed, product, method, expected count, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Recomputed rows append mean logical and structural Dice per defective photo. Prior pooled scores and hit counts must match the substitution archive.
