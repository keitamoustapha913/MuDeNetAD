# Which pixels were part of the damaged object?

A synthetic cut covers both the product and its background. The [first decoder](MOVING_REPAIR.md) learned to reconstruct the entire cut. On compact objects it could fill in empty space inside or around the part. We now compare each pixel's median brightness on the strongest matches with its median on runners-up. Otsu thresholding of the absolute difference gives an estimated material footprint. It kept 148 of 576 pixels in the enlarged bag crops. No outline or object label was supplied.

We trained a shared neural encoder with separate outputs for damage score and erased pixels. Half-plane cuts have random angles and offsets. All variants use a crop radius 1.5 times the discovered patch radius. Only a shortage warning can trigger review. A candidate must exceed the maximum damage score over all healthy validation candidates.

## What mattered on screw bags

We ran each method on all 341 test bags. The [records](moving_material_comparison.txt) include each alert, its area counts and both split summaries. The first number in each pair uses seed 42 and the second uses seed 7.

| Training and selection | Structural replacements | Logical replacements | Mean structural Dice across 82 damaged bags |
|---|---:|---:|---:|
| Original inventory | 0 | 0 | 1.33% / 1.29% |
| Rank synthetic damage above its source and a distractor | 0 | 0 | 1.33% / 1.29% |
| Classify each crop independently | 3 | 1 | 3.66% / 3.55% |
| Erase surrounding context too, predict material only | 6 | 0 | 5.75% / 5.64% |
| Erase surrounding context too, predict entire cut | 6 | 0 | 4.68% / 4.61% |

The relative objective failed to clear the validation threshold. The independent classification objective alone incorrectly replaced logical image 087. Erasing through the background during training preserved every logical and healthy alert in both runs. Selecting the largest decoded area instead of the strongest damage score produced identical alert records under this condition. We have no evidence here of a gain from learned ranking over area.

The two context models changed the same six structural photos at both seeds. Mean Dice on those six rose from 47.09% to 61.64% and from 46.76% to 60.83% when training the decoder only on estimated material. Five images improved. Image 039 regressed from around 50% to 21–22%. Pooled structural Dice across the whole split also fell from 2.18% / 2.16% to 1.90% / 1.88%. Seven large misplaced shortage masks remain per seed. The [main inspector](five_fresh_42.txt) reached 70.82% mean Dice on those six images at seed 42. We kept it unchanged.

This is a retrospective component study. The candidate sets and the thresholds limit how many photographs the new decoder can help. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m moving_material_check "$BAGS"` and `python -B -m unittest tests.test_moving_material` to repeat it.
