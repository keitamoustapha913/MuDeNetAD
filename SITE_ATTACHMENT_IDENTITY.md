# Which end of a shortened part is missing?

After the [blended part experiment](SITE_BLENDED_PARTS.md), we ranked damaged bags by their contribution to the shortfall from 85% structural Dice. For each photo, we took 0.85 times the sum of predicted and annotated areas and subtracted twice the overlap. We averaged this quantity across the two runs. The three largest shortfalls were missing screw heads.

A short measured length has several explanations. The bag may contain an intact screw of the wrong length. A head may have broken off. The detector might also have stopped following the object too early. The earlier localization could extend along most of a shaft or point to the wrong end.

## Training from intact parts

We tried erasing heads in healthy training images. The first classifier struggled to recognize actual breaks. A simpler source of training examples was available in every intact part. One end has a wide attachment and the opposite end is narrow.

The [endpoint classifier](normal_parts/site_attachment_identity.py) uses 163 healthy bags with two usable elongated contours. We sample each of the 326 parts in both directions. The original contour ordering supplies the two training labels. The resulting 652 patches show the ends in a common orientation. A small convolutional network learns to tell them apart with random translations during training. It sees neither manually marked endpoints nor examples of real damage.

## How a warning changes

1. Estimate the two usual lengths from healthy contours. Estimate the attachment extent from the drop in width along the normal silhouettes.
2. Check for one nearly normal length and one shortfall between the attachment extent and 80% of the gap between the normal lengths. This avoids treating a complete switch between length classes as a missing attachment.
3. Examine the end where an attachment is expected. Require the network to classify it as a free end.
4. Locate the strongest rise in brightness near the anchor. Project an outline outward from that edge using the learned attachment dimensions plus a fixed margin.

The review can only replace an existing warning covering less than 3% of the photo. It leaves empty predictions and broad inventory warnings alone. This matters because a misplaced anchor can make an intact object look like a bare end.

The classifier learns appearance from normal examples. Contour ordering, the length tolerances, the brightness edge and the projected outline remain engineered. The experiment depends on the existing route for repeated compact parts and two elongated parts.

## Results on 341 screw bags

Pairs show training seeds 42 and 7. The previous detector included the blended part check. The length-only comparison keeps the same eligibility and outline rules but always accepts the proposed end. Each comparison includes the final color check.

| Metric | Previous | Length alone | Length and learned endpoint |
|---|---:|---:|---:|
| Logical Dice | 91.800 / 90.928% | 91.729 / 90.864% | 91.800 / 90.928% |
| Structural Dice | 74.085 / 68.964% | 73.840 / 71.370% | 76.523 / 71.506% |
| Combined Dice | 91.458 / 90.554% | 91.399 / 90.550% | 91.512 / 90.613% |
| Mean structural Dice per damaged photo | 59.918 / 58.582% | 60.888 / 61.205% | 61.978 / 61.205% |
| Logical photos with overlap out of 137 | 134 / 132 | 128 / 127 | 134 / 132 |
| Damaged photos with overlap out of 82 | 67 / 68 | 67 / 69 | 68 / 69 |

Length alone lost all overlap on six and five previously located logical defects. The learned check preserved every logical and healthy prediction. It changed only three damaged photos, improving Dice on each.

| Damaged photo | Previous Dice | New Dice |
|---|---:|---:|
| 024.png | 40.51 / 2.15% | 89.19 / 87.13% |
| 030.png | 0 / 0% | 85.31 / 85.31% |
| 037.png | 45.78 / 38.95% | 80.69 / 83.76% |

Removing one bag at a time left a minimum pooled structural gain of 1.52 and 1.57 percentage points. Much of the gain comes from reducing excess area. For example, on 037.png at seed 42 the new mask covered fewer true defect pixels (1,070 versus 1,286), while total predicted area fell from 4,242 to 1,276 pixels.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.665% | 88.584% |
| Pooled structural Dice | 86.235% | 85.122% |
| Pooled combined Dice | 88.426% | 88.263% |
| Mean combined Dice per defective photo | 66.681% | 66.307% |

Both pooled structural scores exceed 85% across the five products together. Screw bags and pushpins individually remain below 85%, leaving 13 of 15 product-level targets met. There were 123 and 126 complete misses among 432 damaged products. The two runs still flagged one and eight of 575 healthy products.

## Verification and limitations

We refit the endpoint classifier using cached normal contours and replayed the correction on previous detections. We also reloaded the screw bag photos and reran the template, profile, damage and color stages with the existing discovery and transfer inputs. All 341 rows of predicted area, reference area and overlap agreed between the two procedures at each seed, before and after the color check. We verified reference areas on all 1,568 photos, retaining previous results for the four other products. We did not retrain the complete five-product pipeline.

We examined the three failures during development. Their improvements are retrospective and the sample is small. Independent evaluation is still needed.

For a full evaluation, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --attachment-identity "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
