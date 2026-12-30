# Can the network find a defect on its second try?

The [spatial experiment](SPATIAL_RESPONSE.md) kept only the strongest unexpected region. That choice can discard useful evidence before the detector decides whether to sound an alarm. We separated three questions.

1. Does a useful region exist among the next few peaks?
2. Can a network trained on synthetic changes identify that region?
3. Does the resulting decision help when the full detector returns an empty mask?

## How selection works

The same shared network and normal position profiles generate up to ten regions. Starting with the strongest remaining local maximum, we grow a connected region down to half its peak response. Previously assigned pixels are excluded. This lets us add up pixel counts without counting any pixel twice.

A second [network](normal_parts/response_candidates.py) sees ten measurements of each region, including size, compactness, the hidden response, the original predictor's output and the surrounding contrast. It learns to predict Dice against known synthetic insertions. Every region on an unedited training photograph has target zero. The first 64 normal training images per product provide the position profile. The next 128 provide the original and edited examples for ranking. The underlying dense network was trained on normal photos across all five products, including these images.

We use the same ranker across products. Each product has its own cutoff, the highest candidate score seen on any of its normal validation photos. A score must exceed that value to pass. We compare taking the highest passing score with merging all passing regions. Both choices flag exactly the same images.

Only the diagnostic labeled **oracle** uses real annotations to pick the best single region after prediction. It measures the opportunity available within a fixed list. It cannot be used at inspection time.

## Results before calibration

Each pair gives seeds 42 and 7. Mean Dice is a percentage across individual images. The 575 synthetic insertions use copies of clean test photographs. The 432 structural and 561 logical cases are real benchmark defects.

| Single region | Synthetic | Structural | Logical | Overlap on previously empty structural cases |
|---|---:|---:|---:|---:|
| Strongest peak | 50.16 / 46.81 | 11.69 / 8.32 | 10.12 / 11.00 | 0 of 29 / 7 of 33 |
| Learned choice | 53.45 / 50.84 | 12.23 / 8.18 | 7.42 / 7.27 | 1 of 29 / 4 of 33 |
| Oracle among 3 | 56.59 / 53.91 | 18.62 / 13.23 | 18.76 / 18.08 | 9 of 29 / 14 of 33 |
| Oracle among 5 | 59.19 / 55.96 | 21.94 / 16.60 | 23.54 / 23.76 | 16 of 29 / 19 of 33 |
| Oracle among 10 | 61.66 / 59.30 | 26.79 / 19.44 | 30.99 / 30.49 | 24 of 29 / 24 of 33 |

Overlap means at least one correct pixel. Even the best of ten averaged only 9.59% / 9.71% Dice on the previously empty structural cases. The candidates often touch the right area while covering very little of its shape. Better ranking alone has limited potential on these cases.

## Which change helped?

We swapped the image decision and the region choice independently. An abstention contributes zero Dice on a defective image. Clean alarms count images out of 575.

| Image decision | Region choice | Structural | Logical | Clean alarms |
|---|---|---:|---:|---:|
| Peak | Peak | 2.90 / 2.27 | 1.57 / 3.26 | 12 / 10 |
| Peak | Learned | 2.87 / 2.11 | 0.92 / 2.01 | 12 / 10 |
| Learned | Peak | 5.11 / 3.52 | 2.41 / 1.56 | 8 / 14 |
| Learned | Learned | 5.97 / 4.28 | 2.39 / 1.39 | 8 / 14 |
| Learned | All passing regions | 6.01 / 4.39 | 2.63 / 1.53 | 8 / 14 |

Changing the image decision alone improved structural Dice at both seeds. Changing only the region choice lowered it at both seeds. Once the learned decision was in place, the learned region choice helped. Logical results varied by seed.

These are scores for the experimental network alone. On images where the [full detector](normal_parts/closed_edges_results.py) returned an empty mask, the learned decision accepted no structural cases and added 6 / 13 clean alarms. We kept the full detector unchanged. The next experiment should test whether the network can recover the extent of real defects from weak local evidence. This retrospective comparison uses the same five products throughout and cannot establish transfer to new products.

## Reproduction

Run in the existing five-product environment. Omitting `--checkpoint` retrains the dense model. The collector can also load the same dense weights used in the spatial study. The [audit](normal_parts/response_candidates_results.py) checks all first proposals and validation peaks against that study and verifies pixel counts before replaying the decisions.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.response_candidates_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.response_candidates_results "$out" | cmp - <(xz -dc normal_parts_response_candidates_results.json.xz)
python -m normal_parts.response_candidates_results
python -m unittest tests.test_response_candidates tests.test_spatial_response tests.test_dense_paste tests.test_outline_pairs tests.test_closed_edges
```

For the reported runs we reused the two dense checkpoints from the spatial study. At each seed we fitted the position profiles and ranker twice. Both runs produced byte-identical [records](normal_parts_response_candidates_results.json.xz) for validation, real photographs and synthetic insertions.
