# How reliable is a missing contact alarm?

The [internal contact experiment](COMPOSITION.md#predicting-internal-contacts) recovered seven or eight missed connector defects in the primary runs. Some other initializations flagged intact connectors. A weak peak just below zero was enough to declare an attachment missing, even if the opposite endpoint was uncertain too.

[ContactDetector](normal_parts/inner_contact.py) now uses the unit margin already present in the training loss. The weaker endpoint must have a peak logit below −1 and the other must exceed +1. An ambiguous pair leaves the earlier prediction unchanged. This choice followed the investigation of seeds 11, 19 and 37. Shifting the training crops and averaging scores across training checkpoints did not consistently prevent clean alarms.

## Matched comparisons

Each row holds the earlier detector and all contact masks fixed. The two columns of changes compare the previous zero cutoff with the new margin. A recovery requires overlap with an annotated structural defect on an image where the earlier detector returned an empty mask.

| Earlier seed | Contact seed | Clean alarms before → after | Recoveries before → after | Pooled structural Dice after | Mean structural Dice after |
|---|---|---:|---:|---:|---:|
| 42 | 42 | 0 → 0 | 7 → 7 | 87.02% | 63.81% |
| 7 | 7 | 0 → 0 | 8 → 8 | 87.17% | 64.40% |
| 42 | 11 | 0 → 0 | 7 → 7 | 87.04% | 63.24% |
| 42 | 19 | 1 → 0 | 7 → 6 | 87.06% | 63.07% |
| 42 | 37 | 4 → 0 | 7 → 6 | 86.91% | 62.32% |
| 7 | 11 | 0 → 0 | 8 → 8 | 87.13% | 63.95% |
| 7 | 19 | 6 → 0 | 6 → 3 | 86.95% | 61.08% |
| 7 | 37 | 9 → 1 | 8 → 5 | 86.82% | 62.21% |
| 42 | 101 | 4 → 0 | 7 → 4 | 86.81% | 61.48% |
| 42 | 102 | 0 → 0 | 7 → 7 | 86.79% | 63.05% |
| 7 | 101 | 0 → 0 | 8 → 4 | 86.81% | 61.65% |
| 7 | 102 | 0 → 0 | 8 → 7 | 86.97% | 63.49% |

The normal validation check disabled contact seed 103 on both earlier pipelines. It gave negative peaks on 7 and 9 of 120 normal endpoints respectively, exceeding the allowed 5%. The earlier detector retained all its predictions.

Across the six development refits, clean alarms fell from 20 to 1 and recoveries fell from 43 to 35. I chose the margin before evaluating the additional initializations 101–103. Across the four enabled additional refits, clean alarms fell from 4 to 0 and recoveries from 30 to 22. In particular, seed 101 on the seed-7 pipeline lost four recoveries without removing a clean alarm. These are repeated decisions on the same images. The additional runs test sensitivity to initialization only.

Both primary fits preserved every earlier contact correction. All 15 pooled goals passed at each primary seed. The confidence rule prioritizes avoiding false alarms and can miss weak defects. The earlier detector was replayed from counts. The new fits used normal images for landmark discovery, material learning and contact training. Their primary validations, proposals and pixel counts must agree with the [original archive](normal_parts_inner_contact_results.json) before the [trial archive](normal_parts_inner_contact_stability_results.json) can be scored.

## Reproduce

Run from the repository root with the five-product environment and the extracted connector dataset.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.inner_contact_stability "$WORK/splicing_connectors" "$seed" > "$out/splicing_connectors_$seed.json"
done
python -m normal_parts.inner_contact_stability_results "$out" | cmp - normal_parts_inner_contact_stability_results.json
python -m normal_parts.inner_contact_stability_results
python -m unittest tests.test_inner_contact tests.test_inner_contact_stability
```
