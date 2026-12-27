# Finding faint reflections between components

Four damaged breakfast boxes had empty predictions in both [previous runs](SITE_STEM.md). Thin highlights in smooth areas gave us a way to find them. A single bright line is common on healthy boxes too. We measure how closely the highlights cluster together.

## What the network learns

On the material route, we select the smoothest recurring compartment from good training images. Otsu's method separates low saturation pixels. We measure how much brighter each pixel is than both neighbors five pixels away along either axis. Weighting this difference by the darkest nearby intensity reduces responses near deep shadows. The square averaging window spans a third of the square root of the compartment area, 95 pixels here.

To teach the network where the affected area ends, we generate patches of reflected light on good photos. We add smoothly varying bright spots inside random ellipses and train a small neural network to predict membership in the entire patch from five neighborhood averages. This lets it fill some of the gaps between bright spots.

At inspection time we require the peak average to exceed every healthy validation peak. We retain pixels within 3.5 logit units of the strongest prediction on the low saturation surface. The simulation, contrast measurement, scale choices and margin are engineered. Test cases informed the design and margin.

Use `site_glaze.learn` and `site_glaze.supplement` on the existing material route. We keep every earlier nonempty prediction. This matters because the new check alone also responded on logical photo 035 in the wrong place and on physical photo 018 where a warning already existed.

## Results on the development benchmark

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Complete physical misses on boxes before | 32 | 27 |
| Complete physical misses on boxes after | 28 | 23 |
| Mean structural Dice per damaged box before | 43.57% | 47.03% |
| Mean structural Dice per damaged box after | 46.61% | 50.06% |
| Pooled structural Dice on boxes after | 87.53% | 87.02% |
| Additional healthy alarms | 0 | 0 |

On the four recovered photos (006, 015, 019 and 022), mean Dice was 68.41% and 68.27%. As a control, averaging the same highlight response over 31, 47 or 63 pixels and retaining values above a quarter of the maximum within the same surface gave 63.55%, 64.83% and 62.17%. This small retrospective comparison cannot establish generalization. On photo 019, both neural predictions covered all 1,466 marked pixels but included 2,234 and 2,824 extra pixels.

## Verification

The first command refits both models from healthy photos and recounts the marked, intersecting and predicted pixels on all 275 box images. The second replays the saved counts with earlier stages and checks annotation sizes across all 1,568 photos. Equal counts cannot establish identical mask locations. A fresh end-to-end run and a blind evaluation remain outstanding.

```sh
python -m normal_parts.site_glaze_check "$BOX"
python -m normal_parts.site_glaze_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
