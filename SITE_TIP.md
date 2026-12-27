# Finding a damaged end inside a full tray

The [previous experiment](SITE_TEMPLATE.md) sometimes highlighted an entire compartment when only the end of one pin was damaged. A broad warning could also indicate a real inventory problem. For example, a missing divider can leave all the pins in place.

The stationary route learns the typical component area (633 pixels here) and 15 positions from normal examples. Before checking ends, it requires one separate component per position, each within 25% of typical area, and no warning from the divider check. Only then can [end profiles](END_PROFILE.md) fill an empty prediction or replace a prediction larger than a typical component. A smaller existing warning stays intact.

## Pushpin results

Each pair shows seeds 42 and 7 for the preceding detector. Both use the same end model and fixed divider fit.

| Intervention | Pooled structural Dice | Mean per damaged photo | Complete misses out of 81 |
|---|---:|---:|---:|
| Previous | 58.16 / 53.74% | 59.60 / 55.91% | 12 / 15 |
| Fill empty predictions only | 58.61 / 54.09% | 61.96 / 57.70% | 8 / 12 |
| Also clear unsupported broad warnings | 63.52 / 62.52% | 62.51 / 59.39% | 9 / 12 |
| Replace broad warnings only with positive end evidence | 67.08 / 64.16% | 66.96 / 63.98% | 4 / 6 |

Clearing unsupported warnings lost foreign objects, including structural photo 045. Keeping them preserved three false alarms on 138 good trays in each run. On structural photo 023 the original prediction covered none of the 144 marked pixels. The replacement covered 126 of them with a 163-pixel prediction.

Logical Dice stayed at 91.94% and 91.91%. The other four products were unchanged. This experiment still passes 12 of 15 pooled targets. The size limits and decision order are engineered, and test feedback informed development. These results need independent evaluation.

Run `python -m normal_parts.site_tip_results` to replay the archived counts. To regenerate them run `python -m normal_parts.site_tip_check` with the five product directories as arguments. The selector uses predicted area alone after the visual checks. Annotations measure overlap only.
