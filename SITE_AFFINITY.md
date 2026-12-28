# Can the network decide which marks belong together?

The [split detector](SITE_SPLIT.md) only considered marks separated by one to two estimated radii. It also checked that the surface between them stayed above a fixed color threshold learned from healthy photos. This experiment replaces both decisions at inspection time with a small network. It keeps the same warning maps and outline method.

## How the network learns

The earlier landmark detector supplies object centers and an approximate radius. For each of the strongest 32 local peaks we consider every possible partner. The network sees four measurements.

- Distance between marks.
- Minimum and average color range along the line between them.
- The smallest radius around a single detected center that covers both marks.

We used every third healthy training photo for fitting. One training group samples ordinary pairs and deliberately includes strong warnings on healthy objects. The other favors well-separated points on the same colored surface. To create that group we sample pairs within 1.25 estimated radii of a common center, weighting by squared separation times squared minimum color range. The network learns to distinguish these two sampling distributions. The grouping preference is still human-designed.

At inspection the network assigns each pair a weight. We multiply it by the weaker of the two color-weighted responses and select the highest score. No distance interval or surface color cutoff rejects pairs directly. There is still a threshold on the resulting score, calibrated on healthy images.

The 62 validation images alone allowed an additional healthy warning in seed 7. We also calibrated on 117 other healthy training photos excluded from pair fitting. Earlier stages used those photos, so this is not an independent test.

## Comparison

Every variant starts with the same masks from the [shuffle stage](SITE_SHUFFLE.md). Only breakfast boxes supplied the required component model. The comparison bypasses the earlier split decisions, including when the new network is unavailable.

| Breakfast box decision | Mean structural Dice per damaged photo (%) | Complete misses of 90 | Healthy alarms of 102 |
|---|---:|---:|---:|
| Unweighted pairs, extended calibration | 50.99 / 48.99 | 23 / 27 | 6 / 5 |
| Learned pairs, validation only | 51.98 / 49.66 | 21 / 26 | 6 / 6 |
| Learned pairs, extended calibration | 51.98 / 49.66 | 21 / 26 | 6 / 5 |
| Earlier spacing and surface rules | 51.98 / 49.66 | 21 / 26 | 6 / 5 |

The final learned decision matched the earlier rule-based masks pixel for pixel on 118 and 124 previously empty predictions using the stored fields. Recomputing the fields and refitting the pair scorer also reproduced the per-photo counts. In seed 42 it recovered 052 and 056. In seed 7 it recovered 053 and 056. Other masks carry forward unchanged. Both runs still pass all 15 pooled targets.

This replaces two explicit inference checks without a measured gain over the earlier rules. Several earlier scoring attempts confused nearby responses on the same healthy stem or linked marks on different objects. We selected the training approach and calibration after inspecting benchmark behavior. These results do not establish that the approach transfers to new products. The original component detector, sampling assumptions, synthetic damage and outline rules remain.

## Reproduction

Compare split_surface, affinity_plain, affinity_validation and affinity_reserved.

```sh
python -m unittest tests.test_site_affinity
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --affinity
```
