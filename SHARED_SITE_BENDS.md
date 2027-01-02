# Can simulated bends recover missed damage?

The [recentered body experiment](SHARED_SITE_POSE.md) missed every damaged pixel in 51 of 81 pushpin trays in both runs. In 48 / 46 of those missed photos it produced no mask at all. The remaining 3 / 5 had a mask in the wrong place. We tested a complementary check for changes extending outside the colored component.

## Learning from normal parts

1. Run the existing healthy count check on all five categories. Only pushpins qualified. Use the same 1,440 aligned components from 96 healthy training trays.
2. Use the [recurring exterior region](SHARED_SITE_COMPLETION.md) to determine where to start each window. Read a 27 by 26 patch at both ends, with the left end turned around so both views point outwards. No grid coordinates or extension length are supplied.
3. Compute brightness as the mean of the three color channels and color variation as the largest channel minus the smallest. Normalize each with the training median and the 90th percentile near the axis. The brightness control supplies brightness in both channels.
4. Choose the end with the stronger signal along its center. Train a [small network](normal_parts/shared_site_bends.py) to recognize intact, shortened and bent examples and to outline affected pixels. We reuse the [earlier synthetic edit procedure](SHARED_SITE_TIP.md) with the newly extracted windows. The edit rules, window shape, assumed axis and healthy count requirement remain engineered.
5. Score each component by the difference between the strongest damage output and the intact output. Each score must exceed its own maximum across 69 healthy validation trays. Add the strongest qualifying component's predicted mask to the earlier position, body and exterior masks. If nothing qualifies, retain the previous result.

The weak control uses low signal strength to choose the component and the same neural network to draw its mask. Both ends uses the lower damage score of the two ends to rank components while keeping the stronger signal end for drawing. This second check can suppress an alarm when the initially selected direction was wrong.

After observing false alarms, we also tried requiring agreement between the color and brightness networks on the same component. The agree variant calibrates the minimum of their two scores. Strict requires each network to beat its own healthy maximum. The color model draws the outline. The two networks can choose different ends of the same component.

## Results on real trays

Pairs are seeds 42 and 7. A hit requires one overlapping pixel. Structural Dice pools pixels and includes false alarms on healthy trays. Mean Dice gives each damaged tray equal weight.

| Additional check | Structural Dice | Mean structural Dice | Hits of 81 | Recovered of 51 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|
| None | 31.017 / 29.549% | 16.798 / 16.209% | 30 / 30 | 0 / 0 | 0 / 1 |
| Color, weak signal | 30.796 / 29.341% | 16.727 / 16.062% | 30 / 30 | 0 / 0 | 0 / 1 |
| Brightness network | 31.840 / 31.367% | 21.329 / 23.592% | 37 / 41 | 7 / 11 | 3 / 8 |
| Color network | 34.481 / 32.832% | 28.176 / 27.320% | 46 / 44 | 16 / 14 | 15 / 12 |
| Color, both ends | 31.437 / 30.807% | 18.352 / 20.330% | 32 / 36 | 2 / 6 | 4 / 4 |
| Agreement, shared limit | 34.396 / 32.700% | 27.849 / 25.561% | 45 / 43 | 15 / 13 | 12 / 10 |
| Agreement, separate limits | 32.962 / 32.774% | 22.867 / 25.669% | 38 / 42 | 8 / 12 | 1 / 1 |

The color network reached the most damaged trays. Separate limits gave the best tradeoff among the tested neural additions when keeping healthy alarms to one tray per run. That check maintained 78 of 91 logical hits in both runs, with 85.175 / 85.017% logical Dice and 84.539 / 84.346% combined Dice. It still missed 43 / 39 damaged trays, including 39 / 34 where the detector predicted no pixels. Structural Dice remains far below the 85% goal.

The shared inspector is unchanged. The calibration photos contain only healthy trays, but decisions about which comparisons to run used earlier test results. This is a retrospective experiment on one eligible category.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_bends_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_bends_results.txt) follows the [earlier score columns](SHARED_SITE_COMPLETION.md#reproduction) with two extra counts at the end of each score row. They give newly reached damaged photos and damaged photos with empty predictions. The window row gives height, width, the two training medians and the two normalization spans.

The full retraining report matched a repeat that used independently generated baseline masks. The two previous score rows reproduced the archived position and shape results.
