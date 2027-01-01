# Which end is missing?

The [surface review](SHARED_FINISH.md) examined parts near a learned normal length. A broken part can fall outside that range. On 024 and 037 the detector found regions about 79 and 134 pixels long. The healthy length groups were 115 and 166 pixels. The annotated damage lay beyond the remaining metal.

## Learning the difference between ends

The [new review](normal_parts/shared_stub.py) aligns healthy parts with their broader end first. A small neural classifier learns to distinguish crops from opposite ends using this ordering as a provisional label. It receives no defect annotations.

A narrow region roughly one attachment shorter than a learned length is a candidate. We measure how strongly brightness repeats along its central strip. We compare the strongest frequency above a scale-dependent minimum with the strongest response among similar short candidates in healthy training and validation images.

* If the normal inventory is already complete, mark the additional part.
* Otherwise, if the broader end looks intact, extend the opposite end to the expected length.
* If the broader end looks incomplete, outline the missing attachment there.

These choices and rectangle dimensions are hand-designed. The selected rule requires a repetition score above 80% of the healthy maximum and a prior warning smaller than 60% of the proposed area. We inspected benchmark outcomes when choosing these thresholds. The rule can replace an unrelated small warning.

## Screw bag results

| Method | Structural Dice at seed 42 | Structural Dice at seed 7 |
|---|---:|---:|
| Previous | 80.68% | 79.08% |
| Always mark the attachment end | 81.04% | 79.80% |
| Always mark the opposite end | 80.25% | 78.46% |
| Always mark the observed part | 78.64% | 77.39% |
| Learned ends and inventory, above healthy maximum | 81.47% | 79.90% |
| Learned ends and inventory, selected threshold | 81.62% | 80.38% |

Only four photos changed in each run. Both runs marked 658 of 939 annotated pixels on logical 099, 1,423 of 1,448 on damaged 024, 1,227 of 1,376 on 037 and 1,032 of 1,699 on 065. The stricter threshold missed the opportunity to correct 099 and 037. On 037 the first run already covered 760 pixels. The second run previously marked 81 unrelated pixels. Both runs kept the same healthy alarms. Mean structural Dice per damaged photo reached 68.91 / 68.32%.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the proposals on all 341 bags per seed. The report applies the decision to archived area counts. The live command additionally retrains the preceding stages. Results from the other products are unchanged in the report.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_stub_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_stub_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_stub_report
python -B -m unittest tests.test_shared_stub
```
