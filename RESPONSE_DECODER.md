# Learning mask boundaries from normal photographs

## Why inspect the size of the masks?

The [candidate study](RESPONSE_CANDIDATES.md) found that even an ideal choice among ten regions gave poor Dice on structural defects where the full detector returned an empty mask. We compared each best overlapping candidate with the actual defect. These medians describe only the cases with at least one overlapping candidate. We used the annotations for diagnosis after prediction.

| Previously empty structural cases | Seed 42 | Seed 7 |
|---|---:|---:|
| At least one overlap | 24 of 29 | 24 of 33 |
| Predicted area divided by defect area | 22.78 | 9.60 |
| Precision | 1.4% | 5.3% |
| Recall | 76.6% | 50.1% |

For example, high recall and low precision mean the detector can cover much of a scratch while also marking a large patch of undamaged surface. The earlier method grew a connected region down to half the strongest response. That rule can join an unusual pixel to a much larger region of normal variation.

## What the classifier learns

We froze the shared [dense network](DENSE_PASTE.md). At each location we kept six color and contrast measurements plus twelve neural features. The first 64 normal training photographs for each product provide the expected value and spread of each measurement by location.

On each of the next 128 normal photographs per product we simulate either a color change or material moved from another location. We vary the angle, length, width and edge softness of an ellipse. The training target is its interior before softening. A nearly invisible edit can therefore still have a positive target. We pair each altered crop with a clean crop. One [convolutional classifier](normal_parts/response_decoder.py) is trained across the five products. No product identifiers or defect annotations enter training.

We compare three conditions.

- **Plain** sees the eighteen current measurements. Eighteen additional channels are zero throughout training and evaluation.
- **Relative** also sees how far each measurement is above or below its local normal value in units of normal variation. An inverse hyperbolic sine compresses extreme values. The same seed gives both classifiers identical initialization and batch order.
- **Shifted** uses the relative classifier with its normal reference moved vertically by half the grid height during evaluation. This preserves the distribution of references but breaks their correspondence with the photograph. This intervention can also create inputs outside the training distribution.

We smooth the output logits and retain pixels above the smaller of zero and the peak minus one. We compare the connected region containing the peak with all retained pixels. Each condition has its own cutoff per product, the maximum smoothed peak on normal validation images. Each accepted test image must strictly exceed that cutoff.

## Results

Pairs give seeds 42 and 7. Mean Dice is a percentage across all defective images of the indicated type, including zero scores for abstentions. There are 432 structural and 561 logical cases. We also evaluate 575 pasted outlines on copies of clean test photographs. The clean alarm count uses the 575 unedited originals.

| Calibrated decision and mask | Pasted outlines | Structural | Logical | Clean alarms |
|---|---:|---:|---:|---:|
| Plain | 36.37 / 41.47 | 3.73 / 3.77 | 0.06 / 0.46 | 27 / 60 |
| Shifted | 11.64 / 11.77 | 0.57 / 0.77 | 0.48 / 2.02 | 27 / 27 |
| Relative | 42.75 / 42.72 | 4.88 / 5.35 | 3.31 / 0.67 | 12 / 16 |
| Relative, all regions | 41.04 / 39.03 | 4.89 / 4.68 | 4.39 / 1.11 | 12 / 16 |

The relative classifier improved structural Dice over both controls at both seeds. Moving the reference also increased clean alarms at both seeds. Logical Dice at seed 7 was higher with the shifted reference, so this test does not establish a consistent benefit for logical reasoning.

### Do the masks themselves help?

We held the relative classifier's image decisions fixed and substituted the strongest hidden region from the earlier experiment. Both masks were evaluated on the same 55 / 53 accepted structural photographs. Dice still averages over all 432 structural photographs.

| Mask | Structural overlaps | Structural Dice | Logical Dice |
|---|---:|---:|---:|
| Earlier half-height region | 33 / 26 | 4.50 / 2.67 | 2.75 / 0.81 |
| Learned region | 38 / 38 | 4.88 / 5.35 | 3.31 / 0.67 |

Across accepted structural images the learned mask improved 25 / 29 cases, worsened 15 / 12 and tied 15 / 12. On accepted logical images it improved only 29 / 11 and worsened 54 / 23.

The mask change improved structural Dice at both seeds. The logical effect changed direction. This comparison includes changes in where the peak falls as well as how far the mask extends.

### Should the full detector use this classifier?

We replayed it only on images where the full detector returned an empty mask. It accepted zero of the 29 / 33 missed structural images and added 12 / 16 clean alarms. Even before calibration its strongest region touched only 0 / 2 of those defects. Better boundaries on the accepted images leave the harder problem of locating the missed defects unresolved. The full detector remains unchanged.

The decoder learns a local change signal. Its logical scores remain low. It has no explicit mechanism for relating distant components, and a correctly rendered component in the wrong combination may show little local change. The study is retrospective and includes normal training photographs from all five products.

## Reproduction

We reused the saved dense checkpoints from the position study. The [collector](normal_parts/response_decoder_check.py) also supports retraining the dense network by omitting `--checkpoint` as shown here. The [audit](normal_parts/response_decoder_results.py) checks image coverage, target pixel counts, mask containment counts and validation coverage against the candidate study. The [records](normal_parts_response_decoder_results.json.xz) retain per-image scores and counts.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.response_decoder_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.response_decoder_results "$out" | cmp - <(xz -dc normal_parts_response_decoder_results.json.xz)
python -m normal_parts.response_decoder_results
python -m unittest tests.test_response_decoder tests.test_response_candidates tests.test_spatial_response tests.test_dense_paste tests.test_outline_pairs tests.test_closed_edges
```

We trained both classifiers twice at each seed using the same frozen dense weights. The second pass added the shifted reference control. After excluding that extra control, all validation peaks and all recorded scores and pixel counts for the real and synthetic images matched exactly.
