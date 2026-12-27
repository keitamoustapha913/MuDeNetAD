# How far should a material extend?

The [relative position check](SITE_ANCHOR.md) left nine complete logical misses on bottles. Eight involved the fill level. There was also a large outline problem. The 22 mismatched variants accounted for 573,084 incorrectly marked or missed pixels in the first run. A single fixed outline included parts of the printed labels and missed liquid along the sides.

## Learning material appearance without manual masks

Cluster normal photos using their color histograms. When multiple groups exist, measure how much their average colors vary at each location. Locations above 45% of peak variation inherit their photo's group. Locations below 20% receive a shared background label. Ignore intermediate locations for training. A small neural network predicts these labels from individual pixel colors. It sees neither coordinates nor the product name.

Add the probabilities of all material groups to estimate how much material is visible along each line. Scan from each of four directions on a 144 by 144 grid. The first six consecutive lines above 30% of the maximum median validation profile define an edge. Select the direction with the lowest standard deviation on normal validation images. Reject unreliable boundaries with a standard deviation above 1.5 cells. A synthetic rotation test checks that direction selection follows the images.

Boxes, bags and pins yielded only one group. Connectors had multiple groups but no sufficiently stable edge. On bottles both neural starts found a median edge of 36 and a tolerance of two cells. The tolerance is the maximum normal validation deviation with a floor of two. Both networks must choose the same direction and agree on the sign of a change outside tolerance. For an extension, at least 75% of the predicted material mass in the added area must agree with the dominant material in each fit. This reduces confusion with stains. The empty case requires both networks to measure less than 40% of the smallest validation mass in the high-variation region.

## Drawing the outline

Align normal photos using the silhouette estimated from their borders. In the average silhouette, find bright areas where normal variant means differ little. Close small gaps and remove the bounding rectangles of substantial connected regions. This step assumes that bright stable areas obscure the material. The resulting template follows the photographed object by translation. The proposed area spans the normal and observed boundaries. If the contents are absent, it covers the entire expected material region.

At a normal fill level, the earlier detail templates can also identify an incompatible combination. This requires perfect agreement of the detail and dominant color groups on validation photos. A new detail must match at least as well as the weakest validation match and stay within the largest validation displacement. When the detail and color groups disagree, propose the whole expected region.

For partial discoloration we match each detail class to the material class predicted on normal validation photos. Ambiguous assignments abstain. If at least 10% of the proposed material mass supports the expected class, compare expected and alternative probability along the scan direction. A split maximizing cumulative alternative minus expected mass trims the outline only if the leading section favors the alternative and the remaining section favors the expected material. This assumes one transition. It can miss isolated or repeated color changes.

The network learns the color classes from approximate training labels. The grouping criterion, scan, outline rules and thresholds remain engineered. We examined test failures and compared settings on this benchmark, so the results are retrospective.

## Results on the development benchmark

Pairs give detector starts 42 and 7. Both use a shared alarm decision from the two material networks. Each start supplies its own outline.

| Bottle comparison | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous experimental detector | 72.17 / 72.28 | 53.87 / 57.16 | 69.59 / 70.12 |
| Boundary change with unaligned outline | 74.38 / 74.50 | 53.45 / 56.81 | 71.44 / 71.94 |
| Boundary change with aligned outline | 79.13 / 78.93 | 53.48 / 56.84 | 75.36 / 75.59 |
| Add variant conflicts without extension check | 85.28 / 85.16 | 51.56 / 54.69 | 80.24 / 80.52 |
| Require agreement on added material | 85.26 / 85.13 | 52.64 / 55.61 | 80.35 / 80.58 |
| Also trim partial changes | 85.26 / 85.13 | 56.80 / 57.33 | 81.79 / 81.51 |

Mean logical Dice per defective bottle rose from 69.02% / 68.65% to 81.59% / 81.42%. The boundary check recovered eight of nine complete logical misses, and the variant check recovered the last one. All 142 logical bottle predictions now overlap the annotation. Physical misses fell from 44 / 38 to 41 / 37 out of 94. In structural example 055, trimming reduced the overlap from 32,382 to 8,305 of 36,897 marked pixels at start 42. A single split can discard substantial damage.

Only bottles changed. Across five collections logical Dice reached 82.84% / 82.65%, structural Dice 55.51% / 56.35% and combined Dice 80.24% / 80.16%. Good-photo alarms stayed at 21 / 23 out of 575. Breakfast boxes remain below 80% logical Dice individually at 78.49% / 77.95%. The stronger standalone detector remains unchanged.

## Reproduction

Run `python -m normal_parts.site_fill_check` with the five product directories. This fits the material models and reuses the saved detail predictions. Run `python -m normal_parts.site_fill_results` to replay the comparisons. The selected model uses index 4 with variant and extension checks enabled. The live `normal_parts.site_fill.inspect` function refits both the material and detail models from normal photos.

Separate live refits reproduced the archived decisions on all 330 bottle queries for each start. All 80 replacement masks per start matched the archived areas and overlap counts. Incoming masks were represented by occupied or blank placeholders, and unchanged predictions retained those placeholders.
