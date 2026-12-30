# Does a component agree with its surroundings?

After the [contents check](SITE_REGION_CONTENTS.md), the first run still left 38 logical bottle photos blank, accounting for 955,893 missed pixels. Several contained a familiar fruit drawing on the wrong liquid. Both appearances can be ordinary when seen separately.

The [new comparison](normal_parts/site_part_vote.py) uses the 128 by 128 images and tracked components already available to the regional detector. It reuses [template matching and appearance classification](SITE_VARIANT_TEMPLATES.md) without a second discovery or registration pass. We cluster whole-photo color histograms independently at both seeds. Three groups emerge on bottles and connectors. The other three collections return a single group and skip this check.

Within each group we estimate the median rectangle of each component. The intersection across groups gives a shared area for learning a detail template per group. Matching searches the image for each template, so the part can move. A small network predicts the group from the match strengths. The comparison uses the strongest match directly. A second network predicts the group from the colors outside the shared rectangles. This is a fixed exclusion mask, so moving parts may still enter that view.

A component qualifies only if the two predictions agree on every healthy training and validation photo. The upper bottle region qualified. The lower region and the connector regions failed the agreement check. The strong version additionally requires a test match at least as strong as the weakest healthy match. A disagreement fills an empty prediction with the region of variation among the group mean images. The default comparison applies Otsu thresholding to the square root of the variation. The strict outline drops the square root and the exterior outline removes the shared rectangles.

## Results across five collections

Pairs give seeds 42 and 7. Pooled Dice includes healthy predictions. The direct control retains the network for the surroundings. Both strong outline controls use the learned part vote.

| Policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Overlaps / 993 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|
| Previous contents check | 70.295 / 68.774 | 33.997 / 34.267 | 66.956 / 65.214 | 551 / 543 | 55 / 49 |
| Direct | 71.604 / 70.129 | 32.874 / 33.978 | 67.844 / 66.226 | 580 / 573 | 56 / 50 |
| Learned | 71.695 / 70.135 | 33.209 / 34.578 | 67.926 / 66.305 | 580 / 573 | 55 / 49 |
| Strong direct | 71.776 / 70.297 | 34.044 / 35.167 | 68.290 / 66.659 | 574 / 567 | 56 / 50 |
| Strong learned | 71.866 / 70.386 | 34.677 / 35.808 | 68.444 / 66.808 | 573 / 566 | 55 / 49 |
| Strict outline | 71.708 / 70.211 | 34.606 / 35.629 | 68.293 / 66.642 | 573 / 566 | 55 / 49 |
| Exterior outline | 71.921 / 70.435 | 34.755 / 35.915 | 68.502 / 66.868 | 572 / 565 | 55 / 49 |

Strong learned voting recovered 20 logical bottles and two / three physically damaged bottles. Bottle logical Dice rose from 53.040 / 52.883% to 66.961 / 66.664%. Mean logical Dice across all five collections rose from 49.170 / 48.179% to 51.704 / 50.714%. Excluding the shared rectangles slightly improved pooled Dice but lost one logical overlap per seed. The broad region can overstate small defects. The direct control came close to the network. All gains came from one collection and the benchmark informed the design.

## Reproduction

We refitted the new models on cached images and tracked boxes for both seeds. All seven policies matched the prototype for predicted, annotated and correctly marked pixel counts on every photo. Earlier predictions came from the contents evaluation. Run the full pipeline with

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --votes ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```

The [size and color comparison](SITE_SPAN_VOTES.md) tests another source of agreement when detail matching is unreliable.
