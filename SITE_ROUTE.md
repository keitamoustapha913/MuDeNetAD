# When do repeated centers represent places or moving parts?

The [shared spatial model](BLOCK_EXTENT.md) admitted only eight and nine of 137 logical bag defects. Of those, only five and six outlines touched the defect. Even with the alarm removed, 61 and 56 proposals had no overlap. On pushpin trays the alarm missed 46 and 51 proposals with overlap, while 19 healthy trays raised alarms in both runs.

## Discovering sites from good photos

We repeated the [gradient center search](PEAK_SET.md) at twelve scales. A stable gap in strength suggested four centers on bags and fifteen on trays. The other three products failed the gap check. At least 95% of validation images must reproduce the proposed count.

We match each training photo's centers one-to-one to a template and update the template to the median positions three times. On validation, 99.61% of tray centers and 1.67% of bag centers were within one search radius of their assigned positions in the resized image. Our first rule required every center to match on 95% of photos. Only 65 of 69 trays passed. We revised the rule to require 95% of individual centers and checked whole-photo count reliability separately. This gave a stationary arrangement on trays and a mobile population on bags.

## Learning what fills a place

The stable centers on trays lie near compartment centers. A pin can be anywhere inside. Each pixel goes to its nearest site. The initial foreground examples are the 512 most changed locations relative to a temporal median on every fourth row and column of a good training photo. The median background supplies negative examples. Using negatives from the same real image still flagged 51 and 48 healthy trays.

A neural classifier learns a weight for each color. We encourage the sum of those weights to stay consistent across sites and photos, with a penalty for ambiguous weights. This uses color histograms of normal sites. A second network learns counts from zero, normal and paired normal amounts. We mark the estimated compartment if empty and the selected contents if overfilled. Compartment outlines are clipped using the median spacing. No pin color, grid dimensions, site coordinates or product names enter these decisions.

### Controlled comparison

We used 500 training steps in each control, with identical initial weights and sampling within each seed. Centering the three channels of each pixel removes additive brightness. Pairs show seeds 42 and 7. A valid photo has one predicted item in every site.

| Color features and loss | Valid out of 69 | Logical Dice | Mean logical Dice | Misses out of 91 | Alarms out of 138 |
|---|---:|---:|---:|---:|---:|
| Raw | 58 / 61 | 35.02 / 48.20 | 29.91 / 35.52 | 39 / 34 | 45 / 43 |
| Raw with area consistency | 69 / 68 | 87.31 / 87.17 | 67.53 / 65.45 | 15 / 15 | 30 / 20 |
| Centered | 69 / 69 | 85.33 / 87.77 | 63.20 / 67.13 | 15 / 14 | 10 / 8 |
| Centered with area consistency | 69 / 69 | 91.69 / 91.69 | 75.37 / 75.39 | 13 / 13 | 1 / 1 |

The last model reached 90.88% combined Dice in each run, but structural Dice was only 29.57% and 29.78%. It missed 68 of 81 damaged trays in each run. This remains an experimental inventory detector. The architecture assumes normally occupied sites of similar contents. Benchmark feedback informed the experiments and the choice of features.

## Reproduction

Use an array of the five dataset directories in Bash.

```bash
python -m normal_parts.site_set_check "${roots[@]}"
python -m normal_parts.site_set_check --contrast "${roots[@]}"
python -m normal_parts.site_mass_check "${roots[@]}"
python -m normal_parts.site_mass_check --chroma "${roots[@]}"
python -m normal_parts.site_set_results
```
