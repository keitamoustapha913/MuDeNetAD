# Do learned boundaries keep a warning inside the damaged area?

The [region study](FINE_PROPOSALS.md) found that low score cutoffs connected damage to large healthy regions. We added two outputs to the [fine network](fine_context.py). For each three-pixel tile the new outputs predict whether its right and lower neighbors lie on the opposite side of the simulated defect boundary. The training targets come from differences between adjacent synthetic labels. No real defect annotation or product coordinate enters training.

Training uses the same healthy crops and synthetic changes as the hard example experiment. The additional loss weights a boundary target by 20 and contributes half its average to the objective. Initializing the extra outputs leaves the crop random sequence unchanged. A test with the extra loss disabled reproduced the earlier network's scores after four optimization steps.

## Hold alarm locations fixed

For each product we started at every tile whose score exceeded the maximum on healthy validation photographs. We then grew the mask through neighboring tiles above a cutoff. The learned boundary rule blocks a step whenever the predicted boundary logit is positive. Horizontal and vertical links work in both directions. The original growth rule also permits diagonal steps.

Each pair below shows seed 42 followed by seed 7. These are standalone structural localization results on 432 damaged photographs with false positives on the 575 healthy photographs included in pooled Dice.

| Growth rule | Pooled Dice (%) | Mean Dice per damaged photo (%) | Photos with overlap |
|---|---:|---:|---:|
| Original, score above zero | 6.33 / 6.58 | 7.92 / 5.88 | 52 / 45 |
| Four neighbors, score above zero | 6.33 / 6.64 | 7.92 / 5.88 | 52 / 45 |
| Four neighbors, score above −2 | 3.88 / 4.28 | 2.60 / 1.80 | 56 / 55 |
| Learned boundaries, score above −2 | 2.41 / 4.13 | 4.84 / 4.25 | 52 / 41 |
| Learned boundaries, score above zero | 2.47 / 4.55 | 4.83 / 5.48 | 51 / 40 |

At the wider cutoff the boundary rule reduced highlighted pixels from 5,031,260 to 177,993 in the first run. Correct pixels fell from 143,639 to 30,813. In the second run it reduced highlighted pixels from 4,795,239 to 723,087 while correct pixels fell from 153,685 to 64,105. Blocking every predicted boundary cut out too much real damage.

All five rules triggered on the same photographs, including 23 / 16 healthy alarms. None recovered an empty baseline warning on a defective image. The original growth rule with the extra training objective also fell below the [previous detector](FINE_RANKING.md), which achieved 9.08 / 7.98% pooled structural Dice. This separates the change in training from the change in how warnings grow.

## Reproduction

The audit checks all saved metrics, the sets of alerted photos and the expected ordering of true and false pixel counts between nested masks. The tests also check the actual masks on synthetic grids.

```bash
for seed in 42 7
do
    python -B -m fine_links_check "$seed" "${roots[@]}"
done
python -B -m fine_context_audit five_fresh_42.txt paired_fresh_7.txt fine_links_42.txt.xz fine_links_7.txt.xz
python -B -m unittest tests.test_fine_links tests.test_fine_context tests.test_fine_support
```
