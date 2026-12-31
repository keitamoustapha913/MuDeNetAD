# Can a network learn which suspicious regions matter?

The [restricted search experiment](FINE_COMPETITION.md) showed that distant responses often beat actual damage. We tested a second network on the fine detector trained with [hard healthy examples](FINE_RANKING.md). It sees each connected group of positive tiles. We compared three ways of deciding which groups to keep.

- The peak rule takes the strongest response inside each region.
- The sum rule adds all the positive scores in the region.
- The learned rule uses a neural classifier with 16 hidden units. It receives 11 measurements including the size and shape of the region, how its scores vary, how its colors differ from the healthy reference and how much those colors normally vary.

We used up to 128 healthy training photos and a second copy of each with four rounds of simulated changes. A region receives a positive training label when at least half its tiles changed by more than ten intensity levels in any color channel. The classifier samples positive and negative regions equally during training. Each rule uses its own highest healthy validation response as the cutoff. The rules share identical candidate regions.

## Results across five products

Each pair shows seeds 42 and 7. Pooled scores include false alarms from healthy photographs. These are standalone development results.

| Measurement | Peak | Sum | Learned |
|---|---:|---:|---:|
| Pooled logical Dice (%) | 18.82 / 21.43 | 22.08 / 21.48 | 12.01 / 11.18 |
| Pooled structural Dice (%) | 9.08 / 7.98 | 6.04 / 2.07 | 3.47 / 1.77 |
| Mean structural Dice (%) | 10.59 / 8.23 | 5.12 / 1.88 | 6.84 / 3.62 |
| Physical defects touched out of 432 | 68 / 63 | 33 / 17 | 42 / 28 |
| Healthy alarms out of 575 | 16 / 13 | 26 / 16 | 8 / 15 |

The peak rule reproduced every nonempty prediction's counts from the earlier hard example study. The learned rule increased pooled structural Dice on pushpins from 24.84 / 25.38% to 28.82 / 29.20%, while touching fewer damaged trays. It also reduced healthy pushpin alarms from 6 / 3 to 0 / 1. The improvements did not generalize across products. With the learned rule, the second run touched only one damaged bottle out of 94.

None of the methods recovered a previously empty baseline warning with correct overlap. These results leave the integrated inspector unchanged.

## Reproduction

The first command prints the JSON lines saved in the compressed files. The audit reconstructs scores using all annotated areas and replays each method only on empty baseline predictions.

```bash
for seed in 42 7
do
    python -B -m fine_proposal_check "$seed" "${roots[@]}"
done
python -B -m fine_context_audit five_fresh_42.txt paired_fresh_7.txt fine_proposal_42.txt.xz fine_proposal_7.txt.xz
```

## Can any selector succeed with these candidates?

For each damaged photo we refitted the hard example detector and grouped adjacent tiles above a fixed score cutoff using eight-way connectivity. We gave an oracle access to the true annotation to select the best union of whole regions on that photo. Sorting regions by the fraction of marked pixels inside them and choosing the best prefix maximizes Dice. Uncovered defective pixels still count against the result. The audit checks that all three actual selectors stay within the zero-cutoff limits.

| Raw cutoff | Photos with any candidate overlap out of 432 | Defective pixels inside candidates | Best mean Dice from selecting regions |
|---|---:|---:|---:|
| 0 | 248 / 286 | 13.14 / 18.00% | 25.20 / 26.24% |
| −2 | 428 / 430 | 63.94 / 69.06% | 16.75 / 12.78% |
| −4 | 432 / 432 | 99.90 / 99.92% | 6.02 / 5.62% |

These are limits on whole-region selection using this model and these cutoffs. The oracle is unavailable during inspection. At zero, the detector offers no correct region on 184 / 146 damaged photographs. At −4, almost every damaged pixel is included but the regions also contain extensive healthy background. On screw bags lowering the cutoff from zero to −2 doubled photo coverage from 41 to 82 in both fits, while the best mean Dice fell from 25.2 / 24.6% to 8.7 / 5.3%.

The evidence points toward learning boundaries that can split a broad response before choosing which parts to flag. A stronger selector by itself has little room to help.

```bash
for seed in 42 7
do
    python -B -m fine_support "$seed" "${roots[@]}"
    python -B -m fine_support_audit five_fresh_42.txt "fine_proposal_${seed}.txt.xz" "fine_support_${seed}.txt.xz"
done
python -B -m unittest tests.test_fine_support tests.test_fine_proposals tests.test_fine_ranking tests.test_fine_context
```
