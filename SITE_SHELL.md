# Does a familiar object have the wrong size?

After the [surface comparison](SITE_RESIDUE.md), screw bags had the lowest structural Dice. Four of the largest errors were objects with broad metal rims. Their color was familiar. A detector looking for small stains had little reason to highlight their entire surface.

## Learning from normal objects

Use the [normal routing measurements](SITE_ROUTE.md) to identify a repeated population whose positions vary. Only screw bags qualified. In these images we found four recurring centers at radius ten on the half-resolution grid. The method receives neither a product identifier nor a list of parts.

For each normal training image take the strongest centers at the discovered scale. Measure brightness along 64 directions at 46 distances, normalize each view and summarize each distance by its mean, standard deviation and mean absolute radial change. These 138 measurements describe the transition from an opening to a reflective rim and then to the background.

A small neural network learns to distinguish these examples from larger neighborhoods around other candidate centers on the same good products. At inspection time search for the learned profile at 1.7 to 3.3 times the reference size. Calibrate the strongest response against the maximum on good validation photos. A control uses only the strongest gradient vote at the two largest proposal scales.

## Refining the outline

The network often located the center accurately but underestimated the width of the metal. In the first search, the predicted radii for example 061 were 34 and 54 pixels for the same center. With the smaller estimate, a fixed ring covered just 1,972 of 11,782 annotated pixels.

Search for two boundaries using 128 directions. For a proposed radius R, the inner edge must lie between 0.3R and 0.85R, the outer edge between 0.85R and 2R, with at least 0.2R separation. Maximize the product of the two mean edge strengths divided by the square root of the outer distance. This discounts distant objects. Use the resulting ring as a replacement mask.

The first center search used 1.35, 1.6, 2.4 and 2.9 times the normal voting radius. It missed a low-contrast object in 075. Adding the normal radius and 1.2 times that radius to the inspection search recovered the center. Without the distance discount a distant edge inflated that outline to 22,216 pixels for a 9,439-pixel annotation.

These scales, the circular shape assumption and edge score are engineered. Test errors informed development. The results are retrospective.

## Results on screw bags

Pairs give starts 42 and 7. Physical misses count damaged photographs with zero overlap out of 82. The fixed outline leaves an opening of 55% of the proposed radius.

| Method | Pooled structural Dice (%) | Mean per damaged photo (%) | Physical misses |
|---|---:|---:|---:|
| Previous | 15.09 / 13.95 | 15.19 / 17.33 | 60 / 57 |
| Gradient votes and refined edges | 31.03 / 28.93 | 17.51 / 19.68 | 59 / 55 |
| Learned profiles and fixed outline | 28.61 / 32.92 | 18.70 / 22.58 | 56 / 51 |
| Learned profiles and refined edges | 41.99 / 40.29 | 20.58 / 23.67 | 56 / 51 |

The refined mask in 075 covered 7,422 annotated pixels while predicting 8,088. Only five and six photos received replacements. Large defects account for much of the pooled increase. This check is unlikely to address tears, stains or elongated parts.

Across all five collections pooled structural Dice reached 59.30 / 59.48 with 244 / 232 complete physical misses. Logical Dice stayed at 85.84 / 85.77, combined Dice reached 83.45 / 83.39 and good alarms stayed at 21 / 23 out of 575. The stronger standalone detector remains unchanged.

## Reproduction

Run `python -m normal_parts.site_shell_check` with the five collection directories. It uses saved routing evidence and fits from normal photos. Run `python -m normal_parts.site_shell_results` to replay the controls. Index 7 selects the refined edges. The live `normal_parts.site_shell.inspect` function recomputes routing from the normal images.

Separate live refits matched the archived decisions on all 341 screw-bag queries per start, including area and overlap of all five and six replacements. Blank incoming masks distinguished replacements from abstentions. Replay retained the actual prior counts for abstentions.
