# Checking whether neighboring parts caused a length warning

After the [color review](SITE_CONDITIONAL_TINT.md) one healthy bag triggered an alarm at seed 42 and five did at seed 7. The second run marked 5,480 healthy pixels. We traced four warnings back to the length predictor and reproduced the fifth through the package review after a weak compact detection. In the photos, parts touched or nearly touched. An aligned strip can include the next object or miss the end of the intended one.

## An independent measurement

The [pair check](normal_parts/site_pair_support.py) reuses the 163 healthy examples that supplied reliable endpoint pairs. We learned median lengths of 113.6 and 166.0 pixels and an aligned appearance for each. The check looks for contours around each learned length at several brightness levels. It compares both orientations to the reference after subtracting the mean of each transverse slice.

A good appearance match alone can span empty space between two shorter objects. We check the weakest local brightness along the centerline and require the neural detector to supply a different anchor for each contour. Either end can match. We then cover the fitted segments and compact candidates and measure how much connected texture remains unexplained. The first percentile of validation match quality and centerline brightness sets the lower limits. The upper quartile of validation residual areas sets the maximum. We decline the check if fewer than half of validation photos have both candidates.

An extra compact detection, a strong third elongated detection or an earlier specialized replacement prevents this correction. For an unresolved package warning, a confirmed pair can bypass the fallback search for damage. Checks for openings and extra material still take precedence. No product coordinates or test annotations enter the fit.

## Replay on 341 bags

We refit the transferred predictors from the other four healthy training collections and regenerated reflected endpoint measurements, votes and paired profiles. We compared the profile pipeline with the check off and on, reusing fitted models and observations. The baseline reproduced the healthy alarm areas. The check changed seven photos at the profile stage. We replayed those through the subsequent color and damage reviews. The faint-part and coating reviews retained the final warnings on damaged photos 014 and 022. All 219 defective bags had unchanged predicted area, annotated area and overlap in both runs. These counts do not prove pixel-for-pixel identity.

| Healthy photo | Previous marked pixels, seeds 42 / 7 | New marked pixels |
|---|---:|---:|
| 008 | 0 / 646 | 0 / 0 |
| 065 | 389 / 1,788 | 0 / 0 |
| 070 | 0 / 670 | 0 / 0 |
| 080 | 0 / 1,319 | 0 / 0 |
| 097 | 0 / 1,057 | 0 / 0 |

| Pooled Dice | Previous (%) | With contour check (%) |
|---|---:|---:|
| Screw bag logical | 92.103 / 91.240 | 92.106 / 91.275 |
| Screw bag structural | 85.524 / 83.397 | 85.640 / 84.991 |
| Screw bag combined | 91.975 / 91.115 | 91.977 / 91.150 |
| All five logical | 88.769 / 88.689 | 88.770 / 88.700 |
| All five structural | 86.830 / 85.953 | 86.837 / 86.053 |
| All five combined | 88.578 / 88.425 | 88.579 / 88.436 |

Only screw bags used the profile route. Combining these counts with the four unchanged collections gives zero alarms on 575 healthy photos at both seeds. Mean combined Dice per defective photo stayed at 68.767 / 68.565%. The gain came entirely from removing false positives. At seed 7, twice the overlap of 121,799 pixels divided by 138,538 predicted plus 148,078 annotated pixels gives 84.9911%. This misses the strict 85% target.

This retrospective check assumes two recurrent lengths, uses engineered tolerances and benefited from inspection of benchmark failures. Independent testing is needed to estimate how often it might suppress a genuine defect.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --pair-support "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--conditional-tint` for the preceding configuration.
