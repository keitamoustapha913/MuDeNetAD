# Can the remaining objects predict a hidden part?

The [fixed-grid experiment](SITE_CONTEXT_WEIGHTS.md) missed every logical screw bag at a window width of seven. A screw, nut or washer can move anywhere in the enclosure. We tested whether learning from an unordered collection of regions could recover information a fixed grid loses.

## Discovering candidate regions

The [same search](normal_parts/site_set_completion.py) runs on every twelfth healthy training photo from each collection. It resizes photos to 256 by 192 and searches light and dark connected components at 15 thresholds on four channels. These are grayscale, channel range, saturation and grayscale with small gaps closed. We exclude border components and compare nine area ranges. We select the most repeatable count between 2 and 24, breaking ties by larger count and then larger coverage. Adding bounded area ranges and prioritizing count over coverage helped separate compact parts from larger areas of packaging.

These regions are proposals. In particular, discovering 15 compartments need not imply discovering the 15 objects inside them.

| Collection | Selected count | Matching training photos | Matching validation photos | Matching healthy test photos | Matching logical test photos |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 2 | 322/335 | 53/54 | 94/94 | 106/142 |
| Breakfast box | 2 | 350/351 | 62/62 | 102/102 | 75/83 |
| Screw bag | 4 | 214/360 | 26/60 | 82/122 | 70/137 |
| Splicing connectors | 2 | 327/360 | 53/60 | 99/119 | 85/108 |
| Pushpins | 15 | 372/372 | 69/69 | 138/138 | 76/91 |

## Learning to complete a set

Each region contributes its log area, two measures of shape from its spatial covariance, and each color channel's mean and standard deviation. We hide one member and sort each remaining property independently. Absolute position and input order do not enter the predictor. Sorting properties separately loses information about which properties belong to the same part.

There are five candidate estimates of a missing property. The isolated baseline uses the healthy average. The other estimates use a conserved total, the average of visible values, a fitted linear function of their sum, or the hidden values in 32 similar healthy examples. A small neural network assigns weights to those estimates using past prediction errors and prediction magnitude.

Within each collection, roughly 60% of matching training sets build the memory. The next fifth measures predictor reliability. The last fifth supplies training examples for the shared weighting network when the collection is a source. Each evaluation excludes the entire target collection from neural weight fitting. Target-specific healthy examples still provide the region search, memory, reliability estimates and alarm calibration.

### Healthy validation error on matching sets

Lower is better. The shifted control pairs each prediction with a target from the next validation photo. Pairs show seeds 42 and 7.

| Collection | Isolated | Nearest examples | Learned | Shifted |
|---|---:|---:|---:|---:|
| Juice bottle | 1.011 | 0.336 | 0.327 / 0.330 | 0.400 / 0.399 |
| Breakfast box | 0.910 | 0.618 | 0.609 / 0.611 | 0.875 / 0.879 |
| Screw bag | 0.968 | 0.822 | 0.819 / 0.819 | 1.311 / 1.309 |
| Splicing connectors | 0.970 | 0.587 | 0.584 / 0.590 | 1.336 / 1.340 |
| Pushpins | 1.064 | 1.013 | 0.956 / 0.957 | 1.081 / 1.081 |

The remaining regions were useful on all five collections. Improved prediction on healthy sets did not ensure useful detection. On matching connector test sets the learned mean error ranked a logical defect above a healthy example only about 36% of the time.

## From disconnected regions to recurring types

The low count consistency on screw bags motivated a [second search](normal_parts/site_template_completion.py). On every third training image with the selected count we collect centered crops. The median area determines crop size. A median template searches for the expected number of matches plus one spare. We require separation between the fifth percentile of the weakest expected match and the 95th percentile of the spare on healthy validation images. Their midpoint sets the cutoff.

For each of the expected matches we measure mean brightness and variation in six concentric bands. The [existing split procedure](normal_parts/object_quantity.py) searches for a projection with consistent counts across training sets. We accept its two types only when every validation set of top-ranked candidates has the expected split. Only screw bags passed both checks.

The learned 21 by 21 template produced four above-cutoff matches on 58 of 60 validation photos. When taking the top four regardless of confidence, the discovered two-plus-two split held on 359 of 360 training photos and all 60 validation photos. The held-out network predicted each hidden binary type from the other three with near-zero validation error. This measures agreement with automatically generated labels. There were no human type labels.

As a separate consistency check, we mapped the four highest-ranked centers in each validation photo back to the working resolution. Of 240 centers, 240 and 238 were within 3.2 pixels of the nearest of the four leading [mobile detector](SITE_MOBILE_MATERIAL.md) centers at seeds 42 and 7 respectively. The largest disagreement at seed 7 was 32.48 pixels. This compares two algorithms and does not establish true center accuracy.

### All 137 logical and 122 healthy screw bags

When the spare passes the cutoff, the detector marks circles around all five candidates. A shortage marks the support estimated from training centers. For an expected count, we mark the same support if a completion error exceeds the maximum healthy validation error. This broad outline cannot identify an absent object's true position.

| Decision | Pooled logical Dice | Mean logical Dice | Hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Count alone | 30.593% | 12.066% | 26 | 2 |
| Count and continuous completion | 31.322% | 12.682% | 27 | 5 |
| Count and isolated binary type | 30.593% | 12.066% | 26 | 2 |
| Count and learned type completion | 67.839% | 26.788% | 50 | 2 |
| Direct type counts | 67.839% | 26.788% | 50 | 2 |

Both seeds produced identical pixel counts to direct type counting. The improvement supports representing type composition. This comparison provides no evidence that neural weighting beats counting those types directly.

## All five collections

For the initial region method, mark each region above its validation error maximum. For an unexpected count we abstain unless every validation count agreed, in which case we mark the union of normal regions. The last row uses the template result where it qualifies. Each row includes 575 healthy and 561 logical test photos, with abstentions retained as blank masks.

| Method | Pooled Dice (%) | Mean Dice (%) | Hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Isolated regions, no count alarm | 6.333 | 2.655 | 62 | 18 |
| Learned completion, no count alarm | 9.365 / 9.804 | 4.080 / 4.236 | 81 / 83 | 28 / 27 |
| Learned completion with count alarm | 12.599 / 12.966 | 4.906 / 5.063 | 104 / 106 | 28 / 27 |
| Also use qualified template | 33.254 / 33.552 | 11.446 / 11.603 | 152 / 153 | 28 / 27 |

A fresh run from disk matched the in-memory aggregate results at both seeds. The in-memory check verified annotation areas against the existing audit across all 1,136 healthy and logical test photos. This retrospective experiment leaves the stronger hybrid detector unchanged. Its main limitation is that each product gets just one selected region family. For example, the compact detections do not explain the elongated screws. Matching counts can also conceal a bad segmentation. Structural damage was outside this comparison.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check "${roots[@]}"
python -m unittest discover -s tests -p test_site_set_completion.py
```

The [runner](normal_parts/site_set_completion_check.py) reports prediction errors for the five candidates, learned seeds 42 and 7, then shifted controls. Image AUROC excludes mismatched sets and shifted controls. Localization arrays show pooled Dice, mean Dice, hits and healthy alarms. Template columns are count, continuous 42 and 7, isolated type, learned type 42 and 7, and direct type counts.
