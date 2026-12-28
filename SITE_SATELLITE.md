# A familiar material in an extra piece

Connector 045 contains a short piece of yellow wire beside the connected wire. A model that checks only whether yellow belongs in the picture can overlook it. We investigated whether healthy photos reveal which materials usually form one connected piece when present.

## Learning groups from healthy images

The same procedure runs separately on each product, without names, coordinates or supplied material labels. We blur the image and encode red and blue relative to green, so uniform changes in brightness cancel unless the channels clip. Every sixth training photo supplies pairs of neighboring samples three pixels apart. We sample pairs in proportion to the square root of their frequency so common colors have less influence.

A small neural network assigns color codes to eight groups. It rewards agreement between neighbors and encourages the use of multiple groups. At inspection the network's assignments are stored in a lookup table. A group can mix several materials that have similar colors.

## Deciding when an extra piece matters

We measure the two largest connected areas for every group on healthy validation images after closing small gaps. We keep groups whose largest observed area is more than five times the largest observed runner-up and whose median largest area is less than half its maximum. This looks for a material that varies in amount and usually has one dominant region. Connectors and bottles had qualifying groups. Breakfast boxes, pushpins and screw bags did not.

For each qualifying group we measure the second area after removing thin connections with a 3 by 3 opening, and again after a 5 by 5 closing. We use validation images and every sixth training image starting with the second to set the maxima for these two measurements. A candidate must exceed 1.5 times the corresponding healthy maximum, with a one-pixel floor, in both views. The two candidate areas must overlap. We return the closed area and leave previous nonempty predictions untouched.

## Results

| Connector measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Pooled structural Dice | 87.39% → 87.54% | 86.69% → 86.86% |
| Mean structural Dice per damaged photo | 63.24% → 64.35% | 63.73% → 65.06% |
| Complete misses out of 85 | 15 → 14 | 13 → 11 |

On 045 the predictions covered 755 and 753 of 764 marked pixels. They included 87 and 136 extra pixels, giving 94.02% and 91.11% Dice. In seed 7 the check also highlighted 145 of 1,166 damaged pixels on 019 with 22.12% Dice. That partial recovery illustrates why any overlap is a weak measure of success.

Opening alone added a false warning on healthy bottle 062 in both runs. Closing the narrow gap between two parts of the same region removed it. Closing after opening gave the same predictions as requiring both views here. No healthy or logical predictions changed in the final comparison.

A second fit reproduced the lookup tables, selected groups, thresholds and per-photo counts for both qualifying products at both seeds. The other three products again had no qualifying groups.
The replay reused earlier predictions from the [ownership experiment](SITE_OWNERSHIP.md). Only two photos benefited. We chose the grouping objective, number of groups, connectivity rules and thresholds while investigating the benchmark. These results need independent validation.

## Reproduction

Compare ownership_reserved, satellite_open, satellite_close and satellite_both.

```sh
python -m unittest tests.test_site_satellite
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --satellite
```
