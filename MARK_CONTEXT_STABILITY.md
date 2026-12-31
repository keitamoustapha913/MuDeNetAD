# Making surface warnings less sensitive to initialization

The [surface context model](MARK_CONTEXT.md) found the puncture on breakfast photo 061 with 78.10% Dice at seeds 42 and 7. Seed 97 kept the same 189 correctly identified pixels but marked 265 additional healthy pixels. We checked whether the color boundary had moved or a separate candidate had appeared.

The extra candidate was 23 pixels from the first. Its mismatch score of 37.72 just cleared the healthy limit of 36.87. Replacing the first region with its estimated background reduced the second score to −5.27. The two locations shared surrounding information. A similar replacement on photo 048 also suppressed a second *correct* location. We therefore retained the original image and tested agreement between independent fits.

## Decision

Fit five networks on the same extracted healthy profiles with consecutive seeds starting at the requested seed. Each uses its own healthy calibration. Require at least three votes at **the same candidate** before drawing the connected color mask. A missing calibration contributes no vote. The majority still needs three and fewer than three usable models disable this branch. Only the small mismatch network trains five times. Image loading, contrast search and profile extraction are shared.

## Seed study

We tested all groups of one, three and five from 11 initial fits. After choosing five we repeated the study on 13 additional initializations. A healthy alarm means the group marked at least one candidate on any of 102 healthy test photos. A hit means it accepted a point inside the puncture on 061. An extra point means it also accepted a candidate outside the annotation on that photo.

| Fits | Group size | Groups | Any healthy alarm | Hit | Extra point |
|---|---:|---:|---:|---:|---:|
| Initial | 1 | 11 | 1 | 9 | 2 |
| Initial | 3 | 165 | 0 | 156 | 9 |
| Initial | 5 | 462 | 0 | 462 | 0 |
| Additional | 1 | 13 | 2 | 10 | 0 |
| Additional | 3 | 286 | 11 | 255 | 0 |
| Additional | 5 | 1,287 | 0 | 1,242 | 0 |

Across the additional fits the fraction of groups locating 061 rose from 76.9% to 96.5%. The 45 misses show that a majority can still fail. Groups share models, and every fit uses the same photographs. These [group counts](normal_parts_mark_context_stability_results.json) measure sensitivity to training randomness on a selected example. They cannot establish accuracy on new products.

## Live impact and tradeoffs

The actual groups starting at 42, 7 and 101 each located 061 with 189 correct pixels out of 268 predicted. All three groups also retained the wrong suggestion on 077. Agreement cannot fix a systematic error. At seed 7 the [isolated check](normal_parts_mark_context_vote_results.json) lost 230 correct pixels on 048 and stopped suggesting a mask on 046. At seed 42 it added a correct proposal on 046. These photos already had earlier predictions. The empty-mask guard preserved those predictions at both benchmark seeds. We observed no improvement in overall Dice at those seeds.

## Reproduction

Use the environment and roots from [the five-product setup](LIVE_INVENTORY.md). Focus identifiers are used only by the evaluation code. The comparison reads no annotations during training or calibration.

```bash
python -m normal_parts.mark_context_stability "${roots[1]}" 061
python -m normal_parts.mark_context_stability "${roots[1]}" 061 --additional
for seed in 42 7
do
    python -m normal_parts.mark_context_check "$seed" "${roots[1]}" --single --allow-partial
    python -m normal_parts.mark_context_check "$seed" "${roots[1]}" --allow-partial
done
python -m unittest tests.test_mark_context
```
