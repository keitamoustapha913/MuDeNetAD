# Tightening discoloration outlines

After the [bend refinement](SITE_ARC.md), some small stains had broad warnings. In the second run, photo 037 had 42 marked pixels. The detector highlighted 711 pixels with 30 correct. The new outline highlights 33 with 27 correct. The tighter boundary trades some coverage for much less background.

We estimate which colors are unusual from normal examples twice, using raw pixels and locally smoothed pixels. The raw comparison is calibrated against healthy validation images. When the two regions have at least 75% Dice overlap with each other, we use the smoothed region if it shrinks the warning by more than 20%. We protect warnings at least 1.5 times the typical component area to avoid shrinking whole foreign objects to a colored fragment. The check cannot create a new alarm.

## Pushpin results

| Comparison | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|
| Previous | 83.34% / 81.54% | 77.34% / 75.21% |
| Allow any smaller patch passing the size checks | 51.93% / 52.75% | 29.50% / 30.15% |
| Require agreement | 83.52% / 83.77% | 78.09% / 78.79% |

The overlap check prevents unrelated specks from replacing valid warnings. Thresholds of 50%, 75% and 90% produced identical aggregate scores. Two predictions changed at seed 42 and eight at seed 7. Both runs still missed one physical defect completely and raised one false alarm. Logical Dice stayed at 91.99%. The stationary route selected only pushpins when refitted on the five collections.

The rules were developed with feedback from these test cases. The new scores remain below 85% and need independent evaluation. Recreate the measurements with `python -m normal_parts.site_stain_check "${roots[@]}"` using the five product directories. Run `python -m normal_parts.site_stain_results` for the comparisons.

A fresh fit matched all 620 replay decisions using prior mask areas, including the measured overlap and area of every replacement.
