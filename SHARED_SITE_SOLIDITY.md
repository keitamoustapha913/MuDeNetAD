# Which object belongs in the outline?

On pushpin tray 046, the experimental detector highlighted a healthy pin together with a yellow foreign object. Of the 1,404 pixels it marked, 732 were correct. Keeping only the unfamiliar shape removed 672 incorrect pixels and preserved all 732 correct ones. Reviewing large outline errors after the [border study](SHARED_SITE_GROWTH.md) motivated this experiment.

## Learning a comparison from healthy photos

Imagine stretching a rubber band around the colored part of a pin. Its narrow middle leaves empty space inside the band. A solid rectangular object fills much more of that space. The fraction filled by the outer silhouette is called solidity.

Only pushpins had the same count of separate colored objects across all 96 training and 69 validation photos in this five-product screen. The healthy photos gave a count of 15, an area range of 528 to 752 pixels and a maximum solidity of 0.687. These values come from the images. We chose the shape measurement and the decision rule by hand.

When the count exceeds the usual number, look for objects within the healthy size range that exceed the highest healthy solidity. If any qualify, replace the earlier prediction with their outlines. Otherwise keep the earlier prediction. Replacement could hide a second simultaneous defect.

## Results on 310 pushpin photos

Pairs show seeds 42 and 7. The same four damaged trays changed in both runs, numbered 046, 053, 057 and 064.

| Method | Logical Dice | Structural Dice | Mean Dice per damaged tray | Combined Dice |
|---|---:|---:|---:|---:|
| Previous prediction | 85.176 / 85.017% | 63.538 / 60.467% | 49.070 / 50.866% | 84.873 / 84.657% |
| Replace using shape alone | 84.916 / 84.779% | 63.165 / 60.076% | 47.688 / 49.403% | 84.615 / 84.421% |
| Add surplus outlines | 85.176 / 85.017% | 63.538 / 60.467% | 49.070 / 50.866% | 84.873 / 84.657% |
| Replace only with a surplus | 85.176 / 85.017% | **66.200 / 62.789%** | **50.545 / 52.333%** | 84.921 / 84.704% |

The surplus check removed 2,620 / 2,605 incorrect pixels on damaged trays. It kept the same 20,699 / 21,299 correct pixels, 59 / 63 of 81 damaged trays reached, 78 of 91 logical hits and two alarms on 138 healthy trays. Shape alone reduced both logical and structural Dice. Simply adding the outline left the extra pixels in place.

This is a retrospective, hand-designed correction in a separate experiment. It still misses 22 / 18 damaged trays and falls short of 85% structural Dice. The shared inspector is unchanged.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_solidity_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_solidity_results.txt) lists the typical object count, matching training and validation photo counts and eligibility flag. Limits give minimum and maximum area and maximum solidity. Each result gives seed, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms, mean structural Dice per damaged tray, then correct and incorrect highlighted pixels on damaged trays. Dice values are percentages.

Full retraining and replaying saved baseline predictions produced byte-identical reports.
