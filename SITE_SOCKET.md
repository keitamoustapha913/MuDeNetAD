# Checking connector relationships against visible support bodies

In the [previous experiment](SITE_RIPPLE.md), three good connectors accounted for 50,929 falsely marked pixels at seed 42. The detector also missed 10 of 108 logical defects entirely at each seed. Distinguishing an incompatible combination from a damaged end requires evidence about both the connection and the physical bodies.

## What the system learns

Reuse the [paired support model](BRIDGE.md) on normal photos. Only connectors qualified. It learns which heights and attachment points occur together and trains a small neural classifier to predict the support size from the color of the connecting span. The number of positions and their coordinates come from training images. The [surface model](SITE_SUPPORT.md) separately finds bright bodies, including bodies that have lost their colored tabs.

For each matched pair in training, measure how much taller each body is than its colored region. Require both measurements on at least 80% of training photos. Expand the observed range by half the learned wire width at each end. The resulting range was 4.77 to 32.02 pixels. This check can distinguish two different causes of a short colored region.

- Both the colored region and physical body are short. Check whether the sizes, wire color and attachment positions are compatible.
- Only the colored region is short. Preserve the earlier surface prediction. On damaged connector 076 the measured heights were 116 and 62 pixels on one side.

Use the learned outline for a missing end only when a single physical body is visible. Use the paired model's size, position and multiple-span warnings when the body measurements agree. Leave complete span absence to the previous detector.

## Reviewing broad warnings

When there is a measured path and no relationship warning, review earlier masks larger than the smallest learned colored height times the learned support depth (6,344 pixels). Require matching bodies and a central span thickness within the normal validation maximum. If an endpoint lies outside the colored height, mark a strip around it extending half a support depth into the body and one depth into the gap, with half-height equal to the learned wire width. Otherwise clear the broad warning.

Omitting the thickness check incorrectly cleared nine whole-image logical warnings in each run, reducing logical Dice to 66.68 / 66.69%. The thickness check protects against declaring a connection normal on the evidence of just one visible path. The selection rules and strip geometry are hand-designed. Benchmark failures influenced development.

## Connector results

Pairs give seeds 42 and 7. Mean logical Dice gives each logical photo equal weight.

| Policy | Logical Dice (%) | Mean logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|---:|
| Previous | 86.90 / 86.61 | 60.06 / 60.56 | 66.17 / 64.84 | 85.99 / 85.65 |
| Relationship warnings without body checks | 93.08 / 93.04 | 80.07 / 80.66 | 51.75 / 50.97 | 90.81 / 90.71 |
| Verified size and type only | 90.55 / 90.37 | 70.18 / 70.88 | 66.17 / 64.84 | 89.47 / 89.22 |
| All verified relationship warnings | 93.08 / 93.04 | 80.07 / 80.66 | 66.66 / 65.53 | 91.89 / 91.78 |
| Also review broad warnings | 93.60 / 93.60 | 80.07 / 80.66 | 77.95 / 76.82 | 92.76 / 92.69 |

Logical misses fell from 10 to 4 at each start. Good alarms fell from 7 / 6 to 4 / 3 out of 119. Physical misses stayed at 20 / 18 of 85. Mean structural Dice rose only to 49.25 / 48.93%. On damaged photo 032 the original warning missed all 603 annotated pixels. The replacement is empty and still misses the defect. On 025 and 030 the narrower strips also lost some true pixels.

Across all five products the experimental system reached 87.77 / 87.77% pooled logical, 78.91 / 78.75% structural and 86.94 / 86.95% combined Dice. Both runs pass 11 of 15 pooled targets. These retrospective results need independent evaluation.

## Reproduction

The first command takes the five dataset directories as a Bash array named roots. It uses the archived normal support discovery outcome to skip collections without a model. The live inspector runs discovery from training and validation images. Fresh fits matched the final replay on all 624 connector decisions and changed pixel counts. Earlier masks were represented by placeholders of the saved areas.

```bash
python -m normal_parts.site_socket_check "${roots[@]}"
python -m normal_parts.site_socket_results
python -m unittest tests.test_site_socket
```
