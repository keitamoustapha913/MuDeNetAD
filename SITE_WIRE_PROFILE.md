# Following damage across a broken span

After [socket completion](SITE_SOCKET_FILL.md), the weakest connector outline at seed 42 covered only a few pixels of a cut in a yellow wire. The original trace expected a single long component. A cut split the visible material into shorter fragments. Even when the detector found part of a defect, its outline sometimes crossed intact material and stopped short of other marks.

## Learning on straightened strips

For each healthy example, follow the center of the span and sample a strip around it. Group strips by their typical color. At each distance from the center, estimate the usual color and the covariance of the three color channels. This gives a direct measure of unusual color that accounts for how appearance varies toward the edges.

We also train a three-layer convolutional network on normal strips with artificial slanted marks of different colors and opacity. The network sees color and its difference from the typical profile. It predicts the edited pixels. The training targets come from the simulated changes.

During inspection, if the full trace fails, we interpolate between foreground fragments longer than the learned spacing. Only small existing warnings mostly inside the strip and away from the endpoints qualify. We search within three estimated widths of that warning. The combined method accepts a color distance above five, or above three with positive neural evidence. A smaller proposal replaces the original only if it retains at least 65% of its area and overlaps at most 25% of the original. The cutoffs and synthetic edits are engineered. We inspected benchmark failures while developing these rules.

## Comparing the three methods

Use the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) with the option below. All rows use the same preceding masks. Each pair shows seeds 42 and 7.

| Option | Mean structural Dice per photo | Pooled structural Dice |
|---|---:|---:|
| Omit `--wire-profile` | 71.240 / 71.148% | 88.076 / 87.715% |
| `--wire-profile direct` | 75.308 / 74.557% | 88.329 / 87.936% |
| `--wire-profile neural` | 74.283 / 74.455% | 88.256 / 87.946% |
| `--wire-profile fused` | **75.878 / 74.723%** | 88.379 / 87.945% |

The combined method had the highest per-photo mean at both seeds. On structural photo 006 Dice rose from 11.36 / 25.70% to 76.39 / 77.73%. On 039 at seed 42 the outline worsened slightly, from 55.026% to 54.992%. The network alone had slightly higher pooled structural Dice at seed 7.

The [paired counts](site_wire_profile_counts.csv) changed on 12 and 11 structural photos and one logical photo per seed. Logical photo 001 rose from 65.17% to 79.61 / 79.46%. No healthy masks changed. Mean combined Dice on defective connectors rose from 78.64 / 78.54% to **80.76 / 80.19%**. Individual structural localization remains below 85% at both seeds.

Fresh end-to-end connector runs reproduced all 624 per-photo records across both seeds for the combined method.
