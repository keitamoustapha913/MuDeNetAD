# What if one component is hard to see?

The [distribution comparison](SITE_SPACING.md) found four recurring compact parts on healthy screw bags. If we hid one of the four detections in a fifth of validation photos, the comparison often favored three parts. The separate training check then rejected the entire inventory strategy. A few weak observations could change how the detector inspected every bag.

## What changed

We now choose a candidate count from the healthy training set. Every twelfth photo trains the distribution comparison and the others supply its count estimate. The count still refers to repeated peaks, so four on screw bags excludes the elongated screws. If no count qualifies, inspection uses the spatial model.

For each accepted population we train a second network to distinguish three cases on a single photograph.

- Leave the ranked peak strengths intact.
- Remove one of the expected peaks and promote the next one.
- Insert a strong peak sampled from a healthy example and sort again.

The network sees the normalized differences between successive strengths. Adding a constant or multiplying all strengths by a positive constant leaves these differences unchanged after normalization. Two spare ranks keep the input width fixed through the edits. The mean probability of an intact ranking must exceed one half on healthy validation images. We then use the existing learned position comparison. The detector never receives a product name.

The gradient search, the simulation of missing or extra peaks, the majority rule and the choice of downstream inspections are still engineered. This version scans all training photographs even for products that ultimately use the spatial model, increasing the cost of fitting the selector.

## Healthy screw-bag checks

Each partial corruption trial changes a random subset of the 60 validation observations. The same ten draws are repeated at four training seeds. The table counts how often the full route, population parameters and site centers matched the clean result. The seed repetitions reuse the same data.

| Change to the weakest expected peak | Prior selector | New selector |
|---|---:|---:|
| Remove in 10% of rows | 30/40 | 40/40 |
| Remove in 20% | 2/40 | 40/40 |
| Remove in 30% | 0/40 | 40/40 |
| Duplicate in 20% | 38/40 | 40/40 |
| Duplicate in 30% | 8/40 | 40/40 |

When every row was changed, both methods rejected the original count at all four seeds. The new network correctly classified all 60 clean and all 60 deletion examples individually at each seed, and 59 or 60 of 60 duplicated examples.

We also blurred a patch around the weakest expected center in the original photograph and ran peak detection again. With 20% of validation images blurred, the original count survived in 5/40 trials for the previous network and 40/40 for the new one. With 30% blurred the results were 0/40 and 40/40. A simple majority using the original strength cutoff also passed all 40 trials at both fractions. The largest adjacent gap alone failed even on the clean bags. The blur check measures count support only.

## Other products and limits

On trays the new check preserved the fifteen-site decision in every partial peak edit trial. The previous network kept it in 33/40 and 30/40 trials for duplication at 20% and 30%, respectively. Both networks kept the count in all partial blur trials. The new network correctly classified 66–67 of the 69 intact rankings, 67–68 of the deletion examples and all 69 duplicate examples at each seed. Both products lost count support with blur on every photo.

The live route, population parameters and center coordinates matched the original results on all five full collections. The checks at seeds 42, 7, 13 and 31 also matched with either half of the validation set. With 50 random subsets per product at each of 16 and 32 photos, count support matched the full-data decision in every trial. Bottles, boxes and connectors retained spatial inspection. These checks used healthy reference data. They do not measure localization on defective photos. The last [pixel audit](SITE_FLEX.md) remains the source of the reported Dice scores.

## Reproduction

Use the five product paths in the roots array, with bags and trays at indices two and three.

```bash
python -m normal_parts.site_recount_check "${roots[@]}"
python -m normal_parts.site_recount_blur "${roots[2]}" "${roots[3]}"
python -m unittest tests.test_site_recount tests.test_site_spacing
```

The first command reports previous and new route matches at fractions 0.1, 0.2, 0.3 and 1.0. The second reports count support for the fixed cutoff majority, largest gap majority, earlier network and new network in that order. Each full corruption control runs once per seed.
