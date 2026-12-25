# How reliable is a missing contact alarm?

The [internal contact experiment](COMPOSITION.md#predicting-internal-contacts) recovered seven or eight missed connector defects in the primary runs. Some other initializations flagged intact connectors. A weak peak just below zero was enough to declare an attachment missing, even if the opposite endpoint was uncertain too.

[ContactDetector](normal_parts/inner_contact.py) initially used the unit margin already present in the training loss. The weaker endpoint must have a peak logit below −1 and the other must exceed +1. An ambiguous pair leaves the earlier prediction unchanged. This choice followed the investigation of seeds 11, 19 and 37. Shifting the training crops and averaging scores across training checkpoints did not consistently prevent clean alarms.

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

## Learning confidence from normal responses

A hard margin discarded real defects whenever either endpoint fell just inside the margin. The [current detector](normal_parts/inner_contact.py) still requires opposite signs and an empty earlier prediction. It now asks whether the weaker endpoint resembles a normal contact whose strongest response has been removed.

For each of 720 normal training endpoints, we keep the 65 network scores and make a second example by hiding the strongest score and up to eight samples on each side. A [regularized logistic classifier](normal_parts/contact_confidence.py) learns to distinguish intact and masked profiles using the largest and fifth-largest remaining scores. The second feature measures whether several locations have strong support. It does not require them to be adjacent. We cap the decision threshold at zero and lower it to the first percentile of normal validation scores if that percentile is negative.

The comparison uses identical candidate masks for all three rules. The peak-only classifier tests whether learning a cutoff on the maximum alone suffices. Counts sum repeated decisions across enabled fits. Dice columns average the per-fit percentages.

| Contact initializations | Rule | Recoveries | Clean alarms | Mean per-image structural Dice | Pooled structural Dice |
|---|---|---:|---:|---:|---:|
| Earlier, 10 fits | Fixed margin | 57 | 1 | 62.556% | 86.930% |
| Earlier, 10 fits | Learned peak only | 70 | 8 | 63.348% | 86.937% |
| Earlier, 10 fits | Learned both scores | 72 | 0 | 63.502% | 86.989% |
| New, 5 fits | Fixed margin | 27 | 0 | 62.326% | 86.928% |
| New, 5 fits | Learned peak only | 34 | 3 | 63.226% | 86.904% |
| New, 5 fits | Learned both scores | 36 | 2 | 63.505% | 86.927% |

We selected the features using the earlier refits. Then we tried initializations 211, 212 and 213 with both earlier pipelines. The validation check rejected 211 on pipeline 7 because 7 of 120 normal endpoints had negative peaks. All three rules retained the earlier detector in that case.

The nine extra recoveries came from two fits. With pipeline 42 and initialization 212, recoveries rose from two to seven. With pipeline 7 and initialization 213, they rose from three to seven, but two intact connectors also triggered alarms. Pooled Dice was essentially unchanged across the five fits. We adopted the learned rule for its higher average per-image Dice. These comparisons measure sensitivity to initialization on the same images. Blind generalization remains untested.

Both primary fits kept the same corrections and zero clean alarms. The replay checks every previously archived candidate's peak scores and pixel counts, plus the validation reports. The other four products reuse earlier counts.

### Reproduce the confidence comparison

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.contact_confidence_check "$WORK/splicing_connectors" "$seed" > "$out/splicing_connectors_$seed.json"
done
python -m normal_parts.contact_confidence_results "$out" | cmp - normal_parts_contact_confidence_results.json
python -m normal_parts.contact_confidence_results
python -m unittest tests.test_contact_confidence tests.test_inner_contact tests.test_inner_contact_stability
```
