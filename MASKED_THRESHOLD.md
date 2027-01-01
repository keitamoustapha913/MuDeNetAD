# Could a lower alarm threshold fix screw bags?

On the [learned regions](MASKED_ABLATION.md), the strongest excess score landed inside 36 / 30 logical defects in two runs. Thresholded masks overlapped none. We tested the effect of a different global cutoff on this score alone, before outline growth.

The [diagnostic](masked_threshold.py) refits the same models from healthy training photographs and divides the resized scores by their healthy validation limit. It sweeps thresholds from zero to four times the limit in steps of 1/1,024. The original decision is a strict exceedance at step 1,024. The script checks the original annotated, predicted and overlapping areas, number of localized defects and healthy alarm counts against the [previous experiment](masked_ablation_results.txt).

## Retrospective results

The sweep includes 137 logical defects and 122 healthy bags. Predicted area includes healthy alarms. The two best rows for each seed use test annotations to measure what this particular threshold grid could achieve. They are diagnostic and must stay outside the deployed decision.

| Seed | Choice | Cutoff step | Correct pixels | Predicted pixels | Photos touched | Healthy alarms | Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | Validation | 1,024 | 0 | 0 | 0 | 0 | 0% |
| 42 | Best with healthy photos clear | 876 | 0 | 466 | 0 | 0 | 0% |
| 42 | Best unrestricted | 85 | 4,472,176 | 34,853,849 | 137 | 122 | 21.38% |
| 7 | Validation | 1,024 | 0 | 483 | 0 | 0 | 0% |
| 7 | Best with healthy photos clear | 860 | 0 | 2,990 | 0 | 0 | 0% |
| 7 | Best unrestricted | 75 | 4,686,765 | 41,042,810 | 137 | 122 | 19.52% |

Every tested threshold that kept all healthy bags clear had zero Dice. Ties use the lowest cutoff. Even retrospectively choosing the best threshold raised alarms on every healthy photograph and fell far below the 80% target. This finding applies to one global threshold on this field. It does not bound other scoring rules or models.

The next useful question is how to represent individual moving components. The [earlier conservation study](CONSERVED.md) already tested global sums of appearance patterns. Any new approach should distinguish a change in an object's appearance or position from a change in how many objects are present.

## Reproduction

Use the [ordered product roots](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m masked_threshold "${roots[2]}" | cmp - masked_threshold_results.txt
python -B -m unittest tests.test_masked_threshold
```
