# Can the network learn when to raise a texture alarm?

The [previous experiment](SITE_TEXTURE_LOSS.md) trained a network to outline smooth changes. It never examined most of the synthetic defects because an earlier edge measurement rejected them. In two runs, the outline network received only 73 and 67 of 186 edited examples with a correct hit. We tested replacing that first decision while keeping the same boundary network.

## How the alarm learns

Sample crops from the interiors of discovered material regions in healthy training images. Leave one quarter unchanged. Add smooth ellipses and rotated rectangles to the others. A convolutional network predicts the edited area from color and edge measurements at three scales. It learns from 768 crops. The loss excludes the crop borders. During inspection the network scores the whole image. Each material's alarm threshold is the highest score inside that region on healthy training and validation photos.

The following options replace the value after `--texture-loss` in the [shared command](SITE_INVENTORY_TOTALS.md#reproduction).

| Option | Alarm | Boundary |
|---|---|---|
| learned | Direct edge measurement | Learned |
| neural | Dense network | Learned |
| paired | Lower of two network scores at each position, using adjacent seeds | Learned |
| fused | Sum of neural and direct scores after dividing each by its healthy training standard deviation within the material | Learned |

The fused option still relies on an engineered edge score. We tested it after observing false alarms on healthy benchmark photos. All options preserve any earlier nonempty prediction.

## Real-photo check

All four methods recovered the same previously missed foreign object on breakfast box 026. The neural and paired methods added three healthy alarms at seed 7, on 009, 049 and 096. Agreement did not remove these errors. The fused and original checks each raised zero standalone alarms across all 102 healthy photos at both seeds. The earlier pipeline already marked one healthy box at seed 42.

| Alarm | Dice on 026, seed 42 | Dice on 026, seed 7 |
|---|---:|---:|
| Direct | 87.64% | 84.77% |
| Neural | 85.29% | 80.74% |
| Paired | 85.29% | 80.74% |
| Fused | 85.39% | 82.85% |

The choice of peak moves the input crop for the boundary network. The direct alarm gave the best real outline. No learned alarm recovered another real defect, so the [reported five-product results](SITE_INVENTORY_TOTALS.md) retain the original alarm.

## Simulated changes on validation photos

We edited one location per material in each of 62 healthy photos. Each column pair lists hits and mean Dice over 186 edits, including misses. A hit means at least one correct pixel.

| Alarm | Seed 42 hits | Seed 42 mean | Seed 7 hits | Seed 7 mean |
|---|---:|---:|---:|---:|
| Direct | 73 | 37.17% | 67 | 33.99% |
| Neural | 155 | 74.72% | 151 | 70.82% |
| Paired | 143 | 69.01% | 146 | 69.29% |
| Fused | 155 | 75.44% | 155 | 73.34% |

A second generator blurs the original texture inside irregular polygons with softened edges. Neither network trained on that generator.

| Alarm | Seed 42 hits | Seed 42 mean | Seed 7 hits | Seed 7 mean |
|---|---:|---:|---:|---:|
| Direct | 52 | 23.37% | 60 | 27.61% |
| Neural | 123 | 47.46% | 131 | 51.21% |
| Fused | 119 | 47.88% | 132 | 52.61% |

The fused alarm improved simulated localization under both generators. The clean originals were used to set alarm limits. The edits share backgrounds and the real benchmark guided development. Independent testing remains necessary.

## Reproduction

Run `python -m normal_parts.site_texture_loss_check .artifacts/cross/breakfast_box --alarms --irregular`. The output gives the number of cases, hit counts and mean Dice. Columns are direct outline, learned outline with direct alarm, neural alarm, paired alarm and fused alarm. The tables compare only learned outlines.

A separate run of the comparison program refitted the material model and reproduced all hit counts and mean scores for the original synthetic generator at both seeds. The irregular comparison used the fitted models in memory.
