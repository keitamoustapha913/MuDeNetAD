# Does a smaller view confirm an inventory warning?

On a good breakfast box (026), seed 7 raised a warning covering 38,718 pixels. A count network classified two components as the same type when the normal inventory called for only one of that type. We tested whether features from the middle of each component supported the same warning.

We fitted two CountNet models independently on normal training images using the same learned landmarks. One used the usual radius and the other used half of it. Both learned a one-to-two inventory. We divided the smallest gap between the top two class scores by its tenth percentile on the training set. A changed count and a normalized gap of at least 0.5 qualify as a warning here. This diagnostic omits visibility checks and later decision rules.

| Split | Normal radius | Half radius | Both |
|---|---:|---:|---:|
| 62 normal validation images | 0 / 0 | 0 / 0 | 0 / 0 |
| 102 good test images | 0 / 2 | 1 / 0 | 0 / 0 |
| 83 logical test images | 14 / 16 | 14 / 14 | 13 / 13 |
| 90 structural test images | 1 / 1 | 1 / 4 | 1 / 0 |

Pairs show warning counts at seeds 42 and 7. On good image 026 at seed 7 the gap dropped from 0.60 to 0.03. On damaged image 054 the smaller view found the expected inventory. However, requiring both views would also remove count warnings on logical images. When objects are missing, a feature measured at a low-confidence landmark may describe the background. The next comparison needs to check visibility and preserve independent evidence of damage.

We retained the [verified detector](OVERHANG.md). This diagnostic does not establish a change in Dice.

## Reproduction

Run with the breakfast-box dataset directory in ROOT and an existing output directory in OUT. The archive maps each seed string to the corresponding decompressed JSON object. The last command checks the committed archive against the complete test image list and validation indices.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.core_inventory_check "$ROOT" "$seed" "$OUT/$seed.json.xz"
done
python -m normal_parts.core_inventory_results
```
