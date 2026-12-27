# Learning how far a broken rim has bent

The [short break check](SITE_NOTCH.md) found the opening in screw bag 016. Much of the marked area was still metal, bent inward on one side of the opening. A network trained to find missing material had little reason to highlight that part.

For practice we sample a healthy rim and simulate a small gap. In some examples we shift material toward the center on one side. The shift fades with distance from the break. Other examples include intact parts and gaps without a bend. A convolutional network learns which angles were displaced by more than one radial sample. Its inputs wrap around the circle so the starting angle has no special role.

We extend the original outline only along connected angles. The network sometimes extends an ordinary opening too far. As a check, we take the median healthy brightness profile and find its peak. At least one ray in the detected gap must reach that brightness at the innermost sample before we allow the extension. The peak was 164 on this collection. The rule and simulated deformation remain engineered.

## Comparing the outlines

Pairs give Dice percentages for the original two gap networks. The displacement network uses the same seed as the gap network unless stated otherwise.

| Extension | Bag 016 | Bag 038 |
|---|---:|---:|
| None | 26.54 / 26.11 | 74.21 / 74.21 |
| Connected prediction alone | 52.42 / 53.71 | 74.79 / 43.63 |
| Agreement of displacement seeds 42 and 7 | 52.42 / 53.71 | 74.79 / 74.79 |
| Agreement of displacement seeds 13 and 31 | 52.42 / 53.71 | 41.78 / 41.78 |
| Check brightness inside the opening | 52.42 / 53.71 | 74.21 / 74.21 |
| Same check with displacement seeds 13 and 31 | 52.42 / 53.71 | 74.21 / 74.21 |

The brightness check kept the smaller outline stable across training starts. The larger one now covers 211 / 221 of 531 marked pixels. It still misses more than half of the affected area. Mean structural Dice per damaged bag rose from 76.53% in both runs to 76.85% / 76.86%. No other final counts changed.

This version replaces the short break review on previously empty predictions. It runs only where the existing mobile component detector finds a usable rim. Only screw bags qualified. Test mistakes informed the method, and the same two photographs motivated and evaluated this change. New examples are needed to judge transfer.

## Reproduction

Pass the five dataset paths in the roots array. The check fits the component and gap models and four displacement networks from healthy images. The results command checks the original gap counts, replays the alternatives over archived earlier results and checks annotation sizes.

```bash
python -m normal_parts.site_shear_check "${roots[@]}"
python -m normal_parts.site_shear_results "${roots[@]}"
python -m unittest tests.test_site_shear tests.test_site_notch
```
