# Can two marks explain an existing local alert?

Breakfast structural photo 071 contains two separate marked areas. The fresh baseline covered 160 of the 550 annotated pixels, with 229 predicted pixels in total. The [surface ranker](SURFACE_PEAK_RANK.md) saw a strong difference peak on the smaller mark. A second peak on the same item fell within the larger mark.

## Paired models and a size check

The experiment averages logits from two networks trained with the most suspicious healthy patches as negatives. The alert threshold is the largest average on healthy validation photographs. We consider the highest-scoring item in each photo, keep positions reaching half of its maximum inventory difference score, and require at least two disconnected regions. These are engineered choices. We inspected benchmark errors and tried several fractions on 054 and 071 before this check.

The candidate replaces a previous mask only if the previous area is positive and smaller. The comparison uses area alone. This makes an exact **count replay** possible with the published baseline. The rule cannot recover a previously empty prediction. It could also replace an unrelated small alert, since it does not check spatial overlap with the original prediction. It is excluded from live inference.

For the first fit, the candidate areas on logical photos 001 and 002 were 1,835 and 3,236 pixels. Each original mask covered 195,939 pixels, so both stayed unchanged. Structural 071 was the only replacement. It covered 247 annotated pixels with a 296-pixel prediction. Its Dice rose from 41.08% to 58.39%. Mean structural Dice across 90 damaged boxes rose from 67.22% to 67.41%. Both pooled scores round to 89.40%. All seven empty predictions remained empty.

## Stability check

The second fit repeated the count improvement on 071. It also replaced a good outline on 053 with a poor one. Correct pixels fell from 1,902 to 720. The area rule alone is unreliable.

| Candidate source | Replacements | Pooled structural Dice | Mean structural Dice |
|---|---|---:|---:|
| Original seed 42 baseline | None | 89.398% | 67.22% |
| Inventory 42, rankers 42 and 7 | 071 | 89.402% | 67.41% |
| Inventory 7, rankers 13 and 97 | 053 and 071 | 89.306% | 66.89% |
| Require both fits | 071 | 89.402% | 67.41% |

After seeing the regression we required both fits to propose a larger multi-region mask on the same photo. We retain the first fit's candidate in that case. The decision uses the presence and area of the proposals. Equal counts cannot prove that the two outlines match pixel for pixel. This exploratory condition avoided the regression in the replay. Independent confirmation is needed before adopting it.

## Reproduction

Run `python -B -m surface_peak_review BREAKFAST_ROOT` to fit the [candidate models](surface_peak_review_results.txt). Each line lists the inventory seed, two ranking seeds, validation maximum, photo count and proposals before the size check. Run `python -B -m surface_peak_replay` to apply the size rule independently to the [fresh seed 42 counts](five_fresh_42.txt). The replay holds the baseline fixed so that changes between the two runs reflect proposal variation.
