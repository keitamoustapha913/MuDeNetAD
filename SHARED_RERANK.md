# Which candidates belong in the inventory?

The [paired opening review](SHARED_ANNULUS.md) left a 3,563-pixel false alarm on healthy screw bag 083. The earlier [role model](moving_roles.py) classified only the two largest remaining bright regions after accounting for compact objects. A reflection covering about 3,242 pixels ranked ahead of both screws. The third candidate was a normal long screw.

## Learn which candidates to count

We reuse the [length model](moving_modes.py). It finds peaks in the distribution of elongated regions across healthy training photos. It discovered typical lengths of 115 and 166 pixels and one instance of each. The two screws on 083 measured 115 and 167 pixels. The reflection measured 85 by 61 pixels.

The [new review](normal_parts/shared_rerank.py) scores every candidate. We align grayscale crops to the long axis of each proposed part and use the length groups as provisional training labels. A convolutional network learns to distinguish those groups from other shapes. We average predictions in the original and reversed directions.

* If the neural counts are normal, clear a previous role alarm only when the original role model reproduces that precise mask. This preserves independent damage warnings.
* With no prior warning, count candidates where the class predicted by the network agrees with the length measurement. Require the weakest retained class score to exceed 0.90. If the total count is at least the expected count and the combination differs, outline the surplus. For a substitution with unchanged total count we use the learned length difference to mark the inconsistent portions.

These rules use engineered alignment, thresholds and outline geometry. They were selected on this development benchmark. A coincident unrelated mask can still match a role alarm.

## Results

Pairs show seeds 42 and 7. A hit means that at least one predicted pixel overlaps the annotation. The unfiltered controls both reconsider old warnings and allow new ones.

| Screw bag method | Logical hits of 137 | Mean logical Dice | Structural Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Previous | 89 / 93 | 50.33 / 51.63% | 75.88 / 73.51% | 4 / 6 |
| Length only | 112 / 112 | 61.94 / 61.37% | 66.25 / 64.02% | 8 / 10 |
| Network only | 112 / 113 | 62.41 / 61.96% | 59.60 / 64.41% | 14 / 11 |
| Agreement without confidence filter | 111 / 112 | 61.78 / 61.37% | 72.91 / 70.58% | 5 / 7 |
| **Selected review** | **111 / 112** | **61.78 / 61.46%** | **76.84 / 74.46%** | **3 / 5** |

Requiring agreement for clearing warnings lost a true warning on logical 046 in the second run. The two classifiers disagreed on an additional candidate. Discarding that candidate made the counts look normal. Using all neural assignments for clearing preserved that warning. The confidence filter for new alarms excluded healthy bags 018 and 099 in both runs and missed a possible recovery on logical 059 in the second run.

The selected model recovered 22 / 19 logical cases and cleared healthy 083. Pooled logical Dice reached 84.64 / 84.63% and combined Dice reached 84.48 / 84.44%. The entire structural improvement came from removing the healthy false alarm. The masks on all 82 physically damaged bags stayed unchanged.

## Reproduction

Set BAG to the extracted screw bag directory. The report replays candidate counts on archived predictions. The live comparison refits the screw bag pipeline, requires pixelwise equality for clearing and compares each final predicted area and overlap with the report. Fresh fits of both the new stage and the complete screw bag pipeline reproduced the counts on all 341 photos at both seeds. The other four products use their earlier predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_rerank_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_rerank_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_rerank_report
python -B -m unittest tests.test_shared_rerank
```
