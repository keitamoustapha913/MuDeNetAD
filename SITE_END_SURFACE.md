# Learning what the wide end of a part looks like

The [unexplained material check](SITE_RESIDUE_REVIEW.md) still missed damage in screw bags 026 and 035. In one photo an earlier warning pointed away from the problem. In the other there was no warning. Both photos had a rough surface on the wide end of an otherwise recognizable part.

## Training from healthy photographs

The oriented detector supplies two aligned views per photo. We average the width profiles of its two learned silhouettes and find the steepest drop in the first quarter. Both fits found the transition at column 13. This gives us a region to inspect even when the object has rotated.

Every third healthy training photo supplied 240 end views in total. We measured local brightness, color differences and their standard deviations in seven-by-seven neighborhoods. We tested two ways to recognize an unfamiliar surface.

* A nearest-neighbor search compares small patches against the healthy examples. We average smoothed distances over the end.
* A small neural network distinguishes healthy patches from patches with simulated coatings. We blended 600 sampled views with random colors, opacities and noise. We average the network's probabilities over the end. An exploratory classifier using statistics of entire ends missed photo 035 in both runs.

Each score must exceed its own maximum over 120 end views from 60 healthy validation photos. The distance limits were 12.45 and 12.84. Neural limits differed considerably at 0.409 and 0.168. We require both checks to flag the same component. We preserve warnings larger than a square with side twice the learned scale, and skip photos with strong [two-scale color evidence](SITE_COLOR_REVIEW.md).

## Results

Pairs show seeds 42 and 7. Mean structural Dice gives equal weight to all 82 damaged bags. The healthy column counts photographs flagged among 122 normal bags.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Incoming | 74.275 / 73.067 | 62.555 / 62.696 | 12 / 11 | 3 / 4 |
| Nearest neighbor | 74.742 / 73.483 | 64.116 / 64.033 | 10 / 9 | 4 / 5 |
| Neural classifier | 74.956 / 72.571 | 64.116 / 63.266 | 10 / 10 | 3 / 8 |
| Agreement on the same end | 74.956 / 73.809 | 64.116 / 64.314 | 10 / 9 | 3 / 4 |
| Agreement with margin | **75.015 / 74.020** | **64.252 / 64.598** | **10 / 9** | **3 / 4** |

The neural classifier alone also changed two logical cases in the second run. Agreement preserved all logical and healthy predictions. We projected the aligned end onto the image and expanded it by one third of the learned scale, six pixels here. The expansion increased overlap on 026 from 714 to 1,021 of 1,416 pixels. On 035 it increased overlap from 763 to 1,134 and from 823 to 1,417 of 1,545 pixels. Only these two photographs changed in the final comparison.

The method still misses cases where the end is entirely absent, including photo 030. Only screw bags qualified for the upstream mobile inventory. We inspected benchmark errors when designing the features, simulated changes, decision rules and margin. These two recoveries do not establish blind generalization.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --end-surface
python -m unittest discover -s tests -p test_site_end_surface.py
```

We reused the upstream models and incoming predictions. We extracted fresh views and trained the new classifier at both seeds. Refitting on cached views reproduced its weights exactly. A separate calculation using cached scores matched all 341 final bag records at both seeds. All five methods passed class, annotation area and overlap bounds checks across 1,568 photographs per seed. We have not retrained the full pipeline from scratch.
