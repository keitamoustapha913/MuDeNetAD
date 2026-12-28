# Can one part predict the other?

Two objects can look like a pair even if they have nothing to do with one another. The previous bridge discovery rule counted two separated shapes in at least 90% of a sample of healthy images and checked their separation against their width. It accepted every one of ten connector collections in which we deliberately broke the pairing between photographs.

## How the detector decides

The same procedure runs on every product. It sets aside every fifth normal training photo. On the remainder it finds regions where strong color recurs on a grid at one eighth resolution. The bridge detector needs two regions whose central 90% ranges of colored area overlap. Their centers determine the direction between them. The area check matters because two differently sized regions on bottles can be highly predictive of one another, too.

A small neural network sees the average and spread of the three colors in one region and predicts those six measurements in the other. We train it in both directions with shared weights. On the reserved photos, each direction must beat guessing the destination region's training average. This decision enables the downstream bridge checks for the entire collection. The predictor never receives a product name, a defect mask or a specified position.

## Results on healthy training data

For each of seeds 42, 7 and 13, the new discovery function returned exactly the earlier result on all five intact collections. Connectors returned a color cutoff of 102 and a horizontal axis. Bottles, boxes, bags and pins returned no pair. Rotating the downsampled photos 90 degrees changed the connector axis to vertical and kept the other four inactive. This tests discovery only.

The connector split had 288 fitting and 72 reserved photos. Each number below is the percentage reduction in mean squared prediction error relative to guessing the corresponding average.

| Predictor | First to second | Second to first | Shuffled collections accepted out of 10 |
|---|---:|---:|---:|
| Previous shape rule | — | — | 10 |
| Shared linear regression | 16.36% | 13.51% | 1 |
| Neural, seed 42 | 20.51% | 13.24% | 0 |
| Neural, seed 7 | 20.81% | 13.28% | 0 |
| Neural, seed 13 | 20.37% | 15.22% | 0 |

For each control we shifted the right halves cyclically by 1, 2, 3, 7, 11, 17, 29, 53, 71 or 101 photos before fitting. We reran the previous rule from commit f456a2c on full images split at column 320. The new comparison splits the equivalent 80-column grid at column 40. Every shuffled grid retained two candidate regions. The linear model accepted shift 3. In the weakest neural rejection, one direction was only 0.077 percentage points worse than guessing the mean.

These are collection-level controls. A shift can pair two compatible parts by chance. Shared lighting could also help prediction. The result does not establish wire connectivity or improve measured Dice. Individual frames still rely on engineered segmentation and span checks. This test was designed after examining the products and needs independent replication. The fresh localization run started before this change.

## Reproduce

Run from the repository root with the five dataset paths. The checker reads only train/good and prints the two fractional reductions for each fit.

```bash
python -m normal_parts.reciprocal_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_reciprocal tests.test_bridge tests.test_site_joint tests.test_site_gap tests.test_site_support
```

## Can the relationship locate a defect on one photo?

The discovery step decides whether a whole collection resembles a pair. It does not say which individual photos contain a mismatch. A small fixed region can also miss much of a moving part. We tested whether learning how far each part extends and predicting the area around the pair could help.

On all five training sets we applied the same discovery step. Only connectors qualified. We initialized two soft circular regions at the discovered centers with a common radius based on their average area. Each pixel contributes the remaining weight to a third region. Each region reports three color sums after subtracting the average of each pixel's channels. In turn, the network hides one region's measurements and tries to predict them from the others. We adjusted both the network and the radius to reduce standardized prediction error on the 360 healthy training photos. The radius grew from 6.51 grid cells to 14.91, 14.68 and 14.69.

We then froze the regions and trained fresh predictors. The initial control retains the original radius. The pair control uses the learned radius but removes the surrounding area from the final predictor. All three use the same fitting budget for that final step. Each threshold is the highest average error among 60 healthy validation photos. For a flagged image we highlight regions exceeding their own healthy maximum wherever their combined weight exceeds half. Logical Dice includes false positives on healthy photos.

| Seed | Regions | Logical image AUROC | Healthy alerts / 119 | Logical alerts / 108 | Logical photos with overlap / 108 | Pooled logical Dice |
|---|---|---:|---:|---:|---:|---:|
| 42 | Initial | 69.11% | 10 | 34 | 32 | 53.46% |
| 42 | Pair | 76.70% | 9 | 40 | 39 | 35.39% |
| 42 | Learned with surroundings | 87.08% | 1 | 50 | 50 | 51.68% |
| 7 | Initial | 69.09% | 10 | 32 | 31 | 49.29% |
| 7 | Pair | 76.94% | 7 | 46 | 45 | 32.10% |
| 7 | Learned with surroundings | 85.73% | 1 | 52 | 52 | 51.58% |
| 13 | Initial | 71.58% | 10 | 31 | 31 | 43.75% |
| 13 | Pair | 79.19% | 9 | 45 | 43 | 35.51% |
| 13 | Learned with surroundings | 86.38% | 1 | 52 | 52 | 50.45% |

Learning the extent and using the surroundings improved image ranking and overlap counts in every run. The larger regions can also highlight many unaffected pixels. Pooled Dice fell relative to the initial radius in seed 42. A single color sum per channel discards the positions of individual contacts within each region. Predicting smaller areas inside each part is a promising next experiment.

This standalone experiment remains outside the main detector. It misses over half the logical photos and falls well short of the 80% localization target. We inspected benchmark outcomes while developing the representation. All runs reuse the same test images. The approach assumes two similar parts and a common radial scale.

### Reproduce the individual photo comparison

The checker prints the seed and radii followed by logical AUROC, healthy alerts, logical alerts, structural alerts and logical overlap count, pooled Dice and mean Dice per logical photo. The structural alert count is incidental to this logical experiment.

```bash
python -m normal_parts.reciprocal_context_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_reciprocal_context tests.test_reciprocal
```

## Learning which positions correspond

A wire can move to the wrong opening without much change in total color. The earlier regional predictor missed all 25 logical connector photos numbered 083 through 107 in the first run. Examining those failures motivated the following retrospective experiment.

We split a view along the axis found by the pair detector and read both sides from the outside inward. Each column supplies a color strength and a position relative to the center of the color mass. Two attention heads in one shared network weight the columns to estimate two vertical positions per side. We use the difference between those positions to remove the effect of translation. The loss encourages the differences on opposite sides to agree on healthy photos. A second term encourages variation across photos, using the typical variation of frequently visible columns as a reference. This discourages two heads that always attend to the same point.

A healthy validation limit alone gave six extra healthy test alerts in an early prototype. We subsequently used the largest disagreement observed across healthy training and validation. When the previous context model gives no warning, we outline the area between the two estimated offsets, using that same limit as a margin. The straight interpolation, color weighting, equal halves and assumption of matching offsets are engineered. There are no supplied endpoint coordinates, socket counts or defect labels in the fit.

Only connectors qualified in the five-product comparison. Each row uses the same 108 logical and 119 healthy test photos. Both versions raised one healthy alarm in each run.

| Seed | Logical photos with overlap before → after | Pooled logical Dice before → after | Mean Dice per logical photo before → after |
|---|---:|---:|---:|
| 42 | 50 → 64 | 51.68% → 54.24% | 18.63% → 28.48% |
| 7 | 52 → 75 | 51.58% → 55.87% | 19.06% → 36.06% |
| 13 | 52 → 71 | 50.45% → 54.01% | 18.96% → 33.06% |

We repeated the comparison with random initial weights and with the second side cyclically shifted by one training photo during optimization. All controls used intact healthy calibration. Random weights added 0, 1 and 1 overlaps. Shuffled pairs added 2, 0 and 0. Intact pairs added 14, 23 and 19. The limit ranged from 2.78 to 3.24 grid cells, which helps explain why borderline decisions differed.

The controls support the usefulness of training on true pairs. Several photos still have small breaks and multiple paths that a single relative position cannot describe. The color predictor also continues to issue broad warnings. These results remain below the main detector and the experiment stays separate.

Run the comparison with the same five roots. Spatial rows print the calibration limit in place of AUROC. All rows end with overlap count, pooled Dice and mean Dice per logical photo.

```bash
python -m normal_parts.reciprocal_context_check --spatial "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m unittest tests.test_reciprocal_position tests.test_reciprocal_context tests.test_reciprocal
```

## Predicting the footprint of an absent part

The largest error in the first position run was marking too much of the photo. We counted 5,322,594 extra pixels, 680,221 missed pixels on photos with no prediction and 196,244 missed pixels on photos with a partial prediction. A missing part often disrupted all three regional predictions, turning the whole image into a warning.

We now use the healthy training images to generate rough masks of the two parts. We smooth the brightest color channel, use Otsu thresholding and an opening operation, and keep the largest component in each half. We reflect the second side so that a single network can learn both directions. Its inputs describe the size and center of one part. Its target is the entire opposite mask. A missing side receives a predicted footprint using only the visible side. If both parts are present we can highlight their observed footprints. We keep the original warning when both are absent or both have moved inward beyond the healthy range.

A further check measures how much color occurs between the parts at two thresholds. Both must agree that coverage falls outside the healthy range. When the span is empty, the mask uses the middle 98% of observed healthy vertical offsets relative to the two parts. For excess coverage it marks the visible colored pixels. For a partial interruption longer than any healthy gap it interpolates the trace between the visible ends using typical healthy thickness. The interpolation recovered two overlaps lost when limiting broad warnings to the parts.

### Results on the connector development set

The earlier pair discovery step still excludes the other four products. The comparison uses 108 logical and 119 healthy connector photos. Each run raised one healthy alarm. No earlier logical overlap was lost by the complete sequence.

| Seed | Position only, pooled Dice | Predicted parts, pooled Dice | Parts and span, pooled Dice | Mean Dice per logical photo | Photos with overlap before → after |
|---|---:|---:|---:|---:|---:|
| 42 | 54.24% | 79.69% | 86.00% | 53.42% | 64 → 77 |
| 7 | 55.87% | 81.72% | 87.81% | 59.93% | 75 → 86 |
| 13 | 54.01% | 80.89% | 87.36% | 58.34% | 71 → 84 |

The first run reduced excess pixels to 320,729. The total score benefits greatly from 14 annotations covering the entire image. Excluding those photos while keeping all healthy photos gives the following sensitivity check.

| Seed | Position only | Parts and span |
|---|---:|---:|
| 42 | 20.66% | 57.44% |
| 7 | 24.21% | 64.29% |
| 13 | 22.49% | 62.78% |

### How much did the network contribute?

Substituting the average training mask for the predicted missing part gave 85.79%, 87.62% and 87.17% pooled Dice with the same span checks. On the 12 missing-part examples numbered 035 through 046, mean Dice was 61.37% with the average mask and 67.49%, 67.19% and 67.27% with the network. The large overall gain comes mostly from restricting broad warnings and checking the span. The mask predictor makes a smaller, consistent contribution.

These are retrospective results. The fixed opening size, half views, coverage checks and mask selection rules are engineered. We used test failures to choose them. The experiment remains separate from the main five-product detector. Run the preceding command with `--spatial` to include these comparisons. The footprint rows report healthy masks, then logical overlap count, pooled Dice and mean Dice, followed by the same measures excluding full-image annotations.

## Predicting part size from the material between parts

Several missed connectors had a continuous wire and two matching ends. Their size was incompatible with the wire color. Summing color over a broad region made it hard to separate the wire from the parts around it. Even inside the detected gap, pixels near the ends could dominate the color estimate.

We measure the middle half of the gap, subtract each pixel's average channel intensity and give more weight to vivid colors. We normalize the resulting vector so the total amount of color has less influence. A shared network predicts the area, width and height of a normal end from that vector. The targets are the rough footprints discovered on 360 healthy photos. The model receives no color names or component counts.

We use the larger of the two absolute height errors as the alarm score. The threshold is the highest score across the healthy training and validation photos. On 60 healthy validation photos the network's mean absolute height errors were 0.48, 0.48 and 0.47 grid cells. This validation set also contributed to the threshold.

The check only runs when both ends are present in an ordinary arrangement and the earlier span checks find no empty, crowded or interrupted span. We highlight the visible connection and the bands that would change if we added or removed the predicted difference at either edge. We align the bands by the observed attachments. This outline rule is engineered. A disagreement alone cannot tell us whether the connecting material or the end pieces should be replaced.

### Development results

| Seed | Logical photos with overlap before → after | Pooled logical Dice before → after | Mean Dice per logical photo before → after | Pooled Dice excluding 14 full-image annotations before → after |
|---|---:|---:|---:|---:|
| 42 | 77 → 83 | 86.00% → 89.43% | 53.42% → 61.66% | 57.44% → 69.36% |
| 7 | 86 → 91 | 87.81% → 91.24% | 59.93% → 68.14% | 64.29% → 75.39% |
| 13 | 84 → 89 | 87.36% → 90.82% | 58.34% → 66.54% | 62.78% → 74.07% |

The same 21 logical photos changed in every run. Each improved by at least 4.59 percentage points. Mean Dice on that subset rose from 32.89–33.09% to 75.29%. One of 119 healthy test photos still raised an alarm in each run. Three structural masks also changed, so this is not evidence that a complete structural detector would retain its scores.

Shifting the healthy training targets by one photograph removed all improvement on logical photos. Linear regression produced exactly the same masks as the neural network on all 312 test photos in each run. The useful finding is that the relationship can be estimated from healthy photos. These controls give no evidence that a nonlinear predictor is necessary.

The experiment still misses 17–25 logical defects. Some small interruptions disappear at the current resolution, and several incorrect attachments remain within the learned tolerance. The representations and outline rules were developed using feedback from this benchmark. Only connectors qualified for this check across the five products. These are separate experimental scores.

Use the same five-root command with `--spatial` above. Compare `partner_span`, `scale_linear`, `scale_shuffled` and `scale_neural`. The targeted tests are in `tests.test_reciprocal_scale`.

## Small interruptions and doubled spans

Two groups of logical misses shared a resolution problem. Eight short breaks or overlaps and four doubled wires had no correctly marked pixels in all three size-prediction runs. At a grid spacing of eight pixels, a line nine pixels thick occupied about one cell. Two ends at different heights sometimes appeared to touch.

We kept the earlier discovery and size checks fixed. In the gap between two visible parts, we estimate a representative color from the most colorful pixel in each column. We project the pixels onto this direction after subtracting their average channel intensity. For each column we then measure thickness and the largest change in the vertical center to either neighbor. We leave a margin at each end of twice the median thickness to avoid measuring the parts themselves.

The range control learns the minimum and maximum of each measurement on healthy training and validation photos. A second detector trains a network on healthy measurements and synthetic changes to thickness or position. We simulate absent, duplicated and displaced sections. We use its highest healthy score as its threshold. If all interior columns trigger, the mask follows the visible material. A local interruption uses the neighboring centers and the typical healthy thickness to interpolate the missing area. Both detectors retain the earlier mask when evidence is insufficient.

### How much did resolution matter?

Each row gives mean logical Dice per photo on the same 108 defective connectors. The low-resolution comparison uses the same procedure on the 40 by 80 grid. The other two comparisons use the 320 by 640 inspection images.

| Seed | Previous | Grid range | Full resolution range | Full resolution neural |
|---|---:|---:|---:|---:|
| 42 | 61.66% | 64.70% | 71.57% | 71.55% |
| 7 | 68.14% | 71.18% | 78.04% | 78.03% |
| 13 | 66.54% | 69.58% | 76.45% | 76.39% |

Both full-resolution methods recovered the same 12 missed logical photos. The simpler range check had a small advantage in mean Dice in all three runs. With that check, mean Dice on photos 000–011 rose from 24.04% to 79.42%. On photos 047–058 it rose from 50.88% to 84.65%. These are diagnostic subsets chosen after examining the benchmark.

| Seed | Logical photos with overlap | Pooled logical Dice | Excluding 14 whole-image annotations | Healthy alerts |
|---|---:|---:|---:|---:|
| 42 | 95/108 | 89.85% | 70.64% | 1/119 |
| 7 | 103/108 | 91.65% | 76.59% | 1/119 |
| 13 | 101/108 | 91.23% | 75.28% | 1/119 |

The remaining logical misses include incorrect attachment positions. The range variant also changed 17 structural predictions in each run. Its pooled structural Dice rose from 37.27–37.74% to 39.07–39.98%. The separate connector model is designed for logical localization. It still lacks most of the structural checks in the main detector. Neither full-resolution variant replaces the main results. The advantage over the grid includes the effect of applying the same three-pixel blur at different physical scales.

Run the preceding five-root command with `--spatial`. Compare `scale_neural`, `grid_range`, `grid_neural`, `native_range` and `native_neural`. Structural results use the 85 structural photos and the same 119 healthy photos. The checker reads the masks for evaluation only. The new tests are in `tests.test_reciprocal_section`.

## Correcting for the tilt of each end

The remaining missed connections had a continuous span and compatible parts. A tilted body moves the observed attachment up or down relative to the center of the part. Measuring the attachment too far from the body also lets the curve of the wire obscure the error. A first attempt using a short strip confused the background with the connection in two healthy photos.

We estimate the ordinary span thickness from the healthy training traces. We use it to scale a morphological opening that isolates the colored bodies and to choose a sampling window near each inner edge. The attachment row is a weighted median, using the color direction learned from the middle of the span. We describe each end by the slope of its inner edge, its height and the distance from its center to that edge.

A shared neural network sees these pose measurements and estimates a correction to the observed vertical offset. It never receives the attachment row as input. On healthy photos, we minimize the absolute disagreement between the two corrected offsets. The network gets no defect examples, socket numbers or target corrections. We compare this with leaving the offsets unchanged, fitting a linear correction and training on cyclically shifted partners.

A discrepancy larger than any in healthy training and validation produces a warning. We interpolate the band between the two possible offsets. Its margin is the healthy disagreement limit plus half the typical thickness. We retain the existing scale and interruption decisions. Before adding a warning we check that the tilt and relative attachment distance both fall within the healthy range. This guard was introduced after damaged ends caused three misleading spatial warnings in the first neural run. It is an engineered decision informed by benchmark errors.

### Results after correcting the right endpoint index

The previous stage is `native_range`. These results use the same test photos and three training starts. Only connectors qualified. Each neural run raised one warning on the 119 healthy photos.

| Seed | Overlap before → after | Mean logical Dice before → after | Pooled logical Dice | Pooled excluding full-image masks | Mean excluding full-image masks |
|---|---:|---:|---:|---:|---:|
| 42 | 95 → 108 | 71.57% → 82.65% | 92.94% | 80.68% | 80.07% |
| 7 | 103 → 108 | 78.04% → 82.64% | 92.94% | 80.67% | 80.05% |
| 13 | 101 → 108 | 76.45% → 82.63% | 92.94% | 80.66% | 80.05% |

Only 73 of the 108 logical photos exceeded 80% Dice individually in each run. After excluding 14 full-image annotations, removing the best remaining photo brought mean Dice down to 79.91–79.93%. The poorest individual result was 27.64–29.09% on photo 037, where one end was absent.

| Correction | Logical photos with overlap | Mean logical Dice |
|---|---:|---:|
| None | 107 | 81.99–82.02% |
| Linear | 107 | 82.00–82.04% |
| Neural with shifted partners | 101–103 | 76.90–78.29% |
| Neural with intact partners | 108 | 82.63–82.65% |

Most of the gain comes from measuring near the attachment at inspection resolution. The neural correction adds one overlap over the simpler controls and about 0.6 percentage points in mean Dice. That difference rests on one benchmark and is sensitive to individual photos. The processing still assumes paired ends and uses a designed outline. Structural overlap counts and Dice stayed at the preceding stage's levels, well below the structural target for this separate model.

Use the same five-root command with `--spatial`. Compare `native_range` with `tilt_uncorrected`, `tilt_linear`, `tilt_shuffled` and `tilt_neural`. The targeted tests are in `tests.test_reciprocal_tilt`.

## Locating a missing part from the free end

Photo 037 had the lowest logical Dice in all three tilt runs. In the first run the predicted region was centered about 46 pixels below the annotated region. The previous network saw the shape and position of the surviving part. It had no way to know that the other end of the wire had moved upward.

We now move the two healthy masks to a common local coordinate system before training the partner network. The vertical reference is the observed attachment row. The horizontal reference is the center of the part weighted toward less colorful pixels. All 360 healthy training photos provided both references. The network predicts the opposite mask in these local coordinates from the visible part's area, center and dimensions.

When an existing context alert has exactly one empty footprint, we follow the observed color of the connection from the outside inward. We place the predicted mask at the exposed tip. We retain the earlier prediction if the tip or the surviving attachment is unavailable. A partially visible footprint does not trigger this replacement. The horizontal weighting and the assumption that the tip corresponds to this reference are engineered. We developed them after inspecting benchmark errors.

### Which change mattered?

All 12 missing-part photos (035–046) improved in each run. The control reflects the surviving mask and uses the same local alignment, with no neural prediction of the missing shape.

| Seed | Previous mean Dice on 12 photos | Aligned copy | Aligned neural prediction | Photo 037 before → after |
|---|---:|---:|---:|---:|
| 42 | 67.49% | 88.66% | 89.01% | 28.70% → 87.1% |
| 7 | 67.19% | 88.66% | 88.75% | 29.09% → 86.5% |
| 13 | 67.27% | 88.66% | 88.96% | 27.64% → 87.0% |

The large gain comes from using the endpoint. The neural predictor added less than 0.4 percentage points over the aligned copy. In seed 7 one of the twelve neural masks scored slightly below 80% while all twelve copies cleared that mark.

### Logical results across the connector collection

| Seed | Pooled Dice | Mean Dice per photo | Pooled without 14 full-image annotations | Mean without full-image annotations | Photos above 80% Dice |
|---|---:|---:|---:|---:|---:|
| 42 | 93.57% | 85.05% | 82.44% | 82.82% | 83/108 |
| 7 | 93.58% | 85.03% | 82.45% | 82.80% | 82/108 |
| 13 | 93.57% | 85.05% | 82.44% | 82.82% | 83/108 |

All 108 logical photos retained some overlap. The minimum per-photo Dice rose to 53.27%. The 119 healthy and 85 structurally damaged photos retained their earlier masks. This remains an experimental connector model with poor structural localization. It does not replace the main five-product detector.

Compare `tilt_neural`, `origin_copy` and `origin_neural` in the same five-root run with `--spatial`. The targeted tests are in `tests.test_reciprocal_origin`.

## Tracing a visible connection with unfamiliar color

The largest source of structural overprediction in the first endpoint run was a group of six unfamiliar wire colors. The logical checks interpreted some as missing connections and others as a conflict between the end pieces. On those six photos alone the masks included 134,110 pixels outside the annotation. The detector had already touched each defect, so the problem was its outline.

We use the existing color trace on healthy training photos as an automatic label. From the interior of each span we sample 40 pixels on the trace and 40 off it. A small network learns to distinguish those pixels using only grayscale intensity and the local average and variation in several windows. A linear classifier uses the same samples. Neither predictor receives a hue or a product identifier.

For calibration we compare the widest connected prediction on each healthy validation span with the prediction after removing its central third. We use the midpoint between the weakest intact coverage and the strongest interrupted coverage. We abstain if they overlap. This is a control on the predicted mask, not a simulation of a photographed break.

We apply the check to unfamiliar span colors between two visible parts. The novelty limit comes from Otsu thresholding distances among healthy color directions. A sufficiently continuous grayscale prediction replaces the earlier warning. A truly empty gap retains its original mask. The rule assumes a connected span, and the feature windows and sampling rule were hand-selected.

### Results on 85 structural connector photos

| Seed | Previous pooled Dice | Linear pooled Dice | Neural pooled Dice | Mean Dice per damaged photo before → after | Photos with overlap |
|---|---:|---:|---:|---:|---:|
| 42 | 39.07% | 49.03% | 49.43% | 20.41% → 24.71% | 38 |
| 7 | 39.77% | 50.26% | 50.88% | 20.28% → 24.74% | 37 |
| 13 | 39.98% | 50.49% | 51.05% | 20.33% → 24.78% | 37 |

Only structural photos 067–072 changed. Their mean Dice rose from 19.91% to 80.96%, 83.11% and 82.90% respectively. The linear comparison reached 76.23%, 75.78% and 75.88%. Neural predictions included 3,156, 2,932 and 2,291 excess pixels. Each also covered more annotated pixels than before. The logical and healthy predictions stayed unchanged.

This is retrospective evidence from six photos selected after inspecting the errors. It does not show generalization to other colors or products. At least 47 damaged photos still had no correctly localized pixels. The separate connector experiment remains below the structural target.

Compare `origin_neural`, `gray_linear` and `gray_neural` in the same five-root run with `--spatial`. The targeted tests are in `tests.test_reciprocal_gray`.

## Locating missing sections along a part edge

On 12 previously missed connector photos, one colored part had a deep indentation. We inspected those failures before designing this experiment. We reused the healthy color threshold, trace width and paired orientation from the pose experiment. For each end we trace the edge facing its partner. The distance from the furthest point on that edge gives a 64-sample profile. We interpolate across empty rows, so a completely absent part cannot produce a useful profile.

We train a one-dimensional convolutional network on healthy profiles with artificial indentations. Training adds depth over a random interval of 2–32 samples. The network predicts which samples changed. We require a peak above every healthy training and validation peak and project the longest positive run across the observed part width. The simpler control requires eight consecutive samples deeper than the deepest sustained drop on healthy examples. Both checks run only on empty incoming predictions. The edge representation, synthetic damage and rectangular projection are engineered choices.

### Simulated cuts on healthy validation images

We removed the inward three quarters of one part across a central band and repeated this on the opposite end. Each band height gives 120 examples from the same 60 validation photos. Mirroring puts the edited end on the left. The reference mask is the entire removed rectangle, including any background it contained. These images share their healthy originals with calibration. This tests sensitivity to the simulation and is not an independent evaluation.

| Band height relative to part | Depth control mean Dice | Neural mean Dice across three seeds | Control photos with overlap | Neural photos with overlap |
|---|---:|---:|---:|---:|
| 1/16 | 17.46% | 21.62–23.01% | 61 | 42–44 |
| 1/8 | 44.19% | 27.39–29.63% | 84 | 45–49 |
| 1/4 | 44.52% | 34.24–34.33% | 70 | 51 |

The network missed more simulated cuts at all sizes. Adding depth to an existing profile during training can leave the original edge variation inside a cut. Removing material from the image can flatten that variation or erase a row entirely.

### Structural results on 85 connector photos

| Seed | Previous pooled Dice | Depth pooled Dice | Neural pooled Dice | Mean per photo before → neural | Overlap before → neural | Depth overlap |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 49.43% | 56.43% | 56.35% | 24.71% → 37.62% | 38 → 50 | 51 |
| 7 | 50.88% | 58.09% | 57.96% | 24.74% → 37.65% | 37 → 49 | 51 |
| 13 | 51.05% | 58.24% | 58.12% | 24.78% → 37.69% | 37 → 49 | 51 |

Both approaches recovered structural photos 073–084. The neural check changed only those 12 masks. The depth control also overlapped photo 023 and, for seeds 7 and 13, photo 016. Both retained the single healthy alert and all 108 logical overlaps. The other four products had no eligible pair. These results do not establish a neural advantage. They leave at least 34 complete misses even with the simpler check, so this remains separate from the main detector.

Compare `gray_neural`, `notch_depth` and `notch_neural` in the five-root spatial run. For the simulation, supply the width measured in that run.

```bash
python -m normal_parts.reciprocal_notch_check "$CONNECTORS" --width 9
python -m unittest tests.test_reciprocal_notch
```

## Learning from partially visible cuts

The previous network saw one edge depth per row. It could not tell a narrow strip crossing a gap from an intact row with the same outer edge. We kept the same part bounds and extracted a 64 by 24 grid of color support before morphological opening. We train a convolutional network to identify rows affected by a random rectangular erasure in that grid. The existing healthy peak limit and longest-run projection still apply.

We compared three versions. The first uses only erasures (`notch_cut`). The second also shifts the rows of healthy parts to simulate tilt (`notch_varied`). The third adds a partial foreground strip over the synthetic cut and increases the network's vertical field of view using dilated convolutions (`notch_covered`). Both changes in the third version were tested together. We designed them after seeing a healthy tilted part trigger an alarm and a visible wire divide two defective regions.

### Healthy validation stress test

The same image-level cuts as above give 120 trials per size. Each cell reports the range of mean Dice across seeds 42, 7 and 13.

| Height | Original depth network | Erasure | With tilt | With tilt, strip and wider context |
|---|---:|---:|---:|---:|
| 1/16 | 21.62–23.01% | 54.82–84.04% | 81.39–83.67% | 76.64–81.61% |
| 1/8 | 27.39–29.63% | 75.15–84.90% | 84.39–85.40% | 81.60–85.15% |
| 1/4 | 34.24–34.33% | 85.20–85.44% | 85.43–85.51% | 84.58–85.58% |

The final version overlapped 119–120 of 120 small cuts and every medium and large cut. The tilt-only version often scored higher on these unobstructed rectangles. These artificial cuts match the training task more closely than many real defects do.

### Real connector photos

| Seed | Depth control pooled Dice | Erasure pooled Dice | With tilt | With tilt, strip and wider context | Final mean Dice per damaged photo |
|---|---:|---:|---:|---:|---:|
| 42 | 56.43% | 55.68% | 55.86% | 56.26% | 38.11% |
| 7 | 58.09% | 57.47% | 57.68% | 58.32% | 39.37% |
| 13 | 58.24% | 57.60% | 57.77% | 58.44% | 39.40% |

Erasure alone increased healthy alerts from one to two in 119 photos. Tilt augmentation removed the added alert. The final version changed only structural masks. It recovered photo 020 in all three runs, scoring 52.79–54.19% there. On 079 the wider model improved Dice from 59.25% to 95.71–96.46%. On 084 it improved 63.94% to 66.70%, 94.83% and 93.97%. The original depth network already scored about 94% on 084, so the first run still lost accuracy there.

The final version reached 52 of 85 damaged photos with overlap in all runs, one more than the depth control. The control still had higher pooled Dice in seed 42. There were 33 complete misses per run. These figures come from the separate connector experiment. The final variant was replayed on the saved in-memory incoming masks for the structural and healthy checks. Every logical prediction already had a nonempty mask, which this stage skips. This retrospective comparison leaves the five-product detector unchanged.

Use the same spatial and simulated-cut commands above. Run `python -m unittest tests.test_reciprocal_cut tests.test_reciprocal_notch` for the targeted checks.

## Recognizing a visible part after its color changes

In structural photos 055–066, the usual colored face almost disappears on one side. The body remains visible. In 12 logical examples an entire part is absent. A useful detector has to distinguish these two cases. The previous stage touched all 12 structural annotations but often included the other end or highlighted only a small portion.

### Learning a body outline

For each healthy training photo we alternate between the two ends. We use the coarse brightness footprint as an automatic training label, leaving out a one-cell margin around uncertain edges. We draw 64 inside and 64 outside pixels. The predictors see grayscale intensity and the local average, variation and extrema at four scales relative to the learned trace width. We compare logistic regression with a network with one hidden layer of 24 units.

We require stable color support on both sides throughout healthy training and validation. When exactly one side loses that support, we ask whether the part itself remains visible.

* The coarse control uses the existing brightness footprint on that side.
* The guided classifiers keep the connected region that overlaps the footprint most. They need both footprints to be visible.
* The direct classifiers use the largest connected prediction. On healthy validation halves we compare the smallest dominant region with the largest runner-up. If these ranges separate, we place the area cutoff halfway between them. Otherwise we abstain. A missing body leaves the earlier partner prediction intact.

The direct decision removes the requirement for a coarse test footprint. Training still depends on coarse labels, the paired layout and the rule for missing color.

### Results on real photos

| Seed | Incoming structural Dice | Coarse control | Linear | Neural | Mean per damaged photo, neural | Mean on the 12 changed photos, before → neural |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 56.26% | 50.65% | 70.58% | 69.86% | 41.44% | 65.80% → 89.40% |
| 7 | 58.32% | 53.25% | 73.51% | 71.50% | 42.48% | 65.32% → 87.40% |
| 13 | 58.44% | 53.11% | 73.56% | 74.37% | 43.15% | 65.65% → 92.23% |

The linear classifier led on two starts and the neural classifier led on one. The coarse control by itself averaged 52.86% Dice on these 12 photos. The gain comes from recovering more accurate boundaries. Structural overlap stayed at 52 of 85. The 108 logical overlaps and one healthy alarm in 119 photos did not change. Only the connector collection activated paired inspection in the five-root run.

### Removing color without removing a part

Desaturating one side at a time on 60 healthy validation photos exposed a failure. The guided method could not select the edited side in any of 120 cases because the coarse brightness footprint disappeared. We developed the direct area check in response.

With seed 42, we repeated the edit on both sides separately for 119 healthy test photos. Both direct classifiers highlighted the edited side in 238 of 238 trials. The coarse and guided variants recovered zero. This checks which side is selected. We have no reference outline for these synthetic edits, and each edit affects the entire half including its background. This is a stress test of the surface stage alone.

On the real benchmark we replayed the direct check using the in-memory upstream predictions. For each classifier, all 12 changed masks matched the corresponding guided masks exactly across all three seeds. Neither direct classifier replaced any genuinely missing part. This retrospective result does not establish an advantage for the neural classifier or transfer to new products. The main detector is unchanged.

Compare `notch_covered`, `surface_coarse`, `surface_linear`, `surface_neural`, `surface_direct_linear` and `surface_direct_neural` in the five-root spatial command. The simulation uses the measured trace width.

```bash
python -m normal_parts.reciprocal_surface_check "$CONNECTORS" --width 9 --seed 42
python -m unittest tests.test_reciprocal_surface
```

## Learning to find loose objects between parts

Several missed defects lie between the paired parts. An object can have the same colors as the background, and a healthy wire already crosses that space. We trained a small convolutional network on random crops of healthy gaps. The two inner edges of the existing coarse footprints set the crop boundaries. We reduce each dimension by a factor of four and sample 32 by 32 training patches.

We blend noisy ellipses into the crops and ask the model to predict the changed pixels. The plain and normalized versions differ only in batch normalization after each convolution in the feature extractor. A third version replaces about half of the artificial fills with texture from a rotated copy of the same training patch. It uses batch normalization too. All versions train for 400 updates with batches of 16. The decoder uses a fixed threshold of zero on logits and keeps only connected regions containing a five-by-five mean score above every healthy training and validation peak. Existing nonempty predictions are left alone.

### Stress test on 119 healthy test photos

With seed 42, we rearranged a central square without changing its color histogram. Rotation turns it by 90 degrees. A shift exchanges its left and right halves. The table gives the number of trials with overlap and mean Dice including misses. Sizes refer to reduced gap samples. This test measures the gap classifier alone.

| Edit | Plain | Normalized | Mixed training |
|---|---:|---:|---:|
| Unchanged photos, alarms | 0 | 0 | 1 |
| Rotate 8 × 8 | 1 / 0.63% | 1 / 0.42% | 119 / 88.02% |
| Rotate 16 × 16 | 73 / 50.15% | 22 / 10.47% | 119 / 94.26% |
| Shift 8 × 8 | 0 / 0% | 0 / 0% | 49 / 31.77% |
| Shift 16 × 16 | 2 / 0.68% | 0 / 0% | 0 / 0% |

We added mixed training after reviewing the rotation failures. It makes the training examples more like the rotation test. Its failure on the larger horizontal shifts limits what we can conclude about unfamiliar textures. The square is the reference area even when some pixels happen to keep their original values.

### Real structural defects

| Seed | Incoming pooled Dice | Plain | Normalized | Mixed | Calibrated mixed | Mean per damaged photo, calibrated mixed |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 69.86% | 70.62% | 71.16% | 71.26% | 71.26% | 44.95% |
| 7 | 71.50% | 72.78% | 72.81% | 72.96% | 72.96% | 45.93% |
| 13 | 74.37% | 75.36% | 75.66% | 57.82% | 75.56% | 46.39% |

The normalized network recovered 047, 048 and 051 in all three runs. It reached 55 of 85 photos with overlap and kept the single existing healthy alarm. The plain control missed 051 in seed 42 and raised an extra healthy alarm in seed 13. Mixed training also found part of 018 in all runs, reaching 56 of 85. It added a healthy alarm in seed 42. Every incoming logical mask was already nonempty, so all 108 remained unchanged.

In the third mixed run the median sampled healthy pixel score was positive. The peak test still selected four damaged photos correctly but the connected regions spread across the background. The four masks contained 52,062, 35,474, 23,462 and 58,094 pixels respectively. We kept the peak test and raised the pixel threshold to the larger of zero and the 99th percentile of healthy logits sampled every fourth row and column. The masks shrank to 1,088, 3,616, 4,122 and 1,668 pixels. The two other starts retained a zero threshold. This correction was designed after observing the failure. It does not remove the extra healthy alarm.

The five-root run confirmed that the other four products had no eligible pair before the process terminated during connector evaluation. We fitted the gap networks on the original healthy connector crops and replayed the full 312-photo test set using in-memory incoming masks for the structural and healthy checks. All logical masks were protected by the nonempty check. We verified the calibrated branch using the same fitted mixed networks and checked that the original mixed masks matched exactly. These are retrospective stage results. No main detector predictions changed.

Compare `surface_direct_neural`, `gap_plain`, `gap_normalized`, `gap_mixed` and `gap_calibrated` with the spatial command. Reproduce the stress test and unit checks with

```bash
python -m normal_parts.reciprocal_gap_check "$CONNECTORS" --seed 42
python -m unittest tests.test_reciprocal_gap
```

## Rechecking provisional pair warnings

One healthy photo contributed 32,208 excess pixels in each run. Its two large parts triggered a broad context warning. Before accepting that warning we now predict the height and attachment offset of each part. A shared network sees the color direction of the intervening material, the opposite attachment offset and pose measurements on both ends. We fit on healthy photographs. For each output we use the maximum absolute error over both ends of all healthy training and validation pairs as its limit.

Only a provisional two-part warning is eligible. A missing measurement prevents withdrawal. A specific finding about size, missing parts, interruptions, extra spans, attachment mismatch or unfamiliar color takes priority. This matters because compatible attachment measurements alone cannot rule out damage or an interruption elsewhere. The damage checks still run after a warning is withdrawn.

### Probing the measurements

For a separate control we fit on 300 healthy training photos and calibrate with the remaining 60. We then check 60 healthy validation photos and change their measurements in three ways. These are feature interventions. They do not measure performance on photographs of physical alterations.

| Input | Rejected by linear regression | Rejected by neural prediction |
|---|---:|---:|
| Unchanged | 0/60 | 0/60 |
| Shift one attachment by one third of the median part height | 60/60 | 60/60 |
| Replace one end with the preceding example's end | 53/60 | 53/60 |
| Replace the connecting color with the preceding example's color | 45/60 | 45/60 |

All three starts gave the same decisions by count. Cyclic replacement can preserve a valid relationship. The experiment does not show a neural advantage.

On the benchmark both checks cleared the healthy warning. In seed 42 the verifier also withdrew a two-body warning on damaged photo 016. This initially lost an overlap. The subsequent cut classifier localized the damage instead. The incoming prediction had marked 17,040 pixels for a defect of 867 pixels. Seeds 7 and 13 had already localized that defect. The intervention was designed after inspecting these errors.

Compare `gray_neural`, `verify_linear`, `verify_neural`, `notch_covered` and `gap_normalized` with the spatial command. The feature probe uses the measured trace width.

```bash
python -m normal_parts.reciprocal_verify_check "$CONNECTORS" --width 9
python -m unittest tests.test_reciprocal_verify
```

## Choosing the surplus part by position

A third component can be larger than either expected part. On structural photo 050, picking the smallest component pointed to a correctly installed part and lost all overlap with the actual defect. We tested whether normal placements could resolve the ambiguity.

We apply the same grayscale segmenter across the entire image so an object crossing the center stays connected. We reuse the area threshold learned from healthy halves. On full healthy validation photos we require a stable object count and separate ranges of horizontal center positions along the discovered pairing axis. At inference each range must contain exactly one qualifying object. Only then can objects outside all ranges replace an earlier warning. The size control marks the smallest surplus regions using the same detected count.

This method assumes stable non-overlapping positions and separated objects. A merged prediction can hide an extra part. The count and position checks are engineered rules using neural segmentation. They do not learn general inventory reasoning.

| Seed | Previous normalized gap Dice | After pair verification | Size control | Position check | Mean per damaged photo after position check |
|---|---:|---:|---:|---:|---:|
| 42 | 71.16% | 78.65% | 77.63% | 80.34% | 45.62% |
| 7 | 72.81% | 77.86% | 76.81% | 79.46% | 45.75% |
| 13 | 75.66% | 80.80% | 79.88% | 82.66% | 46.56% |

The table shows pooled structural Dice except in the final column. We completed a fresh five-root spatial run through pair verification and the normalized gap check. Only connectors activated this experiment. We then replayed the inventory check on all 312 connector photos with the in-memory upstream results. The incoming structural scores matched the fresh run for each seed. Only the neural segmenter passed the inventory calibration checks. Both controls changed only 049 and 050. The position check scored 85.69–91.82% on 049 and 88.79–90.13% on 050. The size control lost 050 in every run.

The position check kept the normalized branch's zero healthy alerts on 119 photos and all 108 logical overlaps. Pooled logical Dice was 93.91% to two decimal places in all three runs. Structural overlap stayed at 55 of 85. The main benefit came from avoiding large overpredictions. These retrospective results still fall short of the structural target, and 30 photos still have no structural overlap. The mixed gap branch is a separate comparison.

Compare `gap_normalized`, `inventory_size_neural` and `inventory_position_neural` in the spatial command. Run `python -m unittest tests.test_reciprocal_inventory` for the targeted checks.

## Calibrating the edge of a visible body

The grayscale network reliably found the interiors of many visible parts. Its training labels omit uncertain pixels near the outline. In the first run, 120,273 of the 120,451 pixels marked across structural photos 055–066 were correct, but the annotations covered 146,893 pixels. The masks often stopped inside the visible edge.

We measure this gap on healthy validation images. Starting from the largest predicted region on each half, we average the grayscale gradient on each successive square ring, including the inner edge. The distance with the strongest mean signal gives a single expansion radius for the fit. A maximum on the outer search limit leaves the mask alone. The search extends one learned trace width. The control uses half the trace width rounded to a whole pixel.

Only direct neural body predictions and surplus parts from the position check receive this correction. The method assumes a consistent edge offset across these two types of prediction. We inspected the test outlines and compared several expansion sizes during development. The final radius is computed using healthy images only.

## Detecting a missing attachment from the inside

A wire can end near the right place while leaving the opening empty. We built a separate check that learns from the relationship between the visible trace outside a part and the appearance of the rows inside it. Each end is oriented toward its partner and adjusted for tilt. A small convolutional network predicts attachment evidence for each interior row. The positive labels come from rows near the measured exterior attachment on healthy training photos.

The full model sees all 30 sampled columns. The selected model sees the longest contiguous region with a strong standardized color difference between rows near and far from healthy attachments. We determine that interval by Otsu thresholding the column scores. Both variants use that interval to draw the warning. The expected row comes from the opposite end's attachment relative to its center.

Each end must have at least one row with evidence as strong as the weakest healthy example. We leave previous warnings untouched and abstain if either pose is missing. This makes some detached ends ineligible. A small interior warning may overlap a real defect but miss the disconnected stretch outside the opening.

### Fresh connector evaluation

At `9f02d2f` we fitted the experimental pipeline from the original photos for each of three training seeds. The five-root invocation skipped the four collections without eligible pairs and finished seed 42 for connectors before the process stopped. We then completed fresh connector runs for all three seeds, including both attachment variants. The normalized gap branch feeds the inventory and boundary stages. Each column below is pooled structural Dice.

| Seed | After inventory | Half-width expansion | Healthy gradient | Full attachment input | Selected columns |
|---|---:|---:|---:|---:|---:|
| 42 | 80.34% | 85.34% | 85.38% | 85.40% | 85.43% |
| 7 | 79.46% | 85.14% | 85.65% | 85.64% | 85.68% |
| 13 | 82.66% | 85.65% | 85.65% | 85.69% | 85.69% |

Both expansion methods passed the pooled target. The fixed control used four pixels throughout. The gradient method expanded five pixels in the first two runs and four in the third. The improvement mainly reflects more complete outlines on large parts. Both methods still overlapped 55 of 85 damaged photos before the attachment check.

The full attachment input overlapped 60, 58 and 61 damaged photos, with one healthy alert in seed 7. The selected input used six of the 30 columns. It recovered three, two and six additional damaged photos over the gradient stage with zero alerts on 119 healthy photos. Neither variant consistently won on individual defects. For example, on photo 025 the new interior warning covered only a small fraction of the disconnected wire and scored 6.09% Dice when triggered.

| Selected input | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete structural misses |
|---|---:|---:|---:|---:|---:|
| 42 | 93.91% | 85.43% | 93.47% | 47.76% | 27/85 |
| 7 | 93.91% | 85.68% | 93.48% | 47.75% | 28/85 |
| 13 | 93.91% | 85.69% | 93.48% | 49.05% | 24/85 |

All 108 logical defects had overlap. Mean logical Dice was 85.03–85.05%. Excluding the 14 full-image annotations reduced pooled logical Dice to 83.25–83.26%. Combined Dice sums intersections and areas across the two defect groups and counts healthy predictions once.

### Sensitivity to individual photos

We independently re-counted the selected variant's structural masks in memory. All runs used 259,765 annotated structural pixels. For each of the 85 damaged photos, we subtracted its intersection and areas from the totals and recomputed Dice without refitting. Removing any healthy photo leaves the scores unchanged because this variant had zero healthy false positives.

| Seed | Predicted pixels | Intersection | Lowest Dice after one omission | Omissions at or below 85% |
|---|---:|---:|---:|---:|
| 42 | 235,830 | 211,691 | 84.48% | 8 |
| 7 | 231,459 | 210,447 | 84.75% | 4 |
| 13 | 239,437 | 213,884 | 84.75% | 4 |

These retrospective scores clear the three pooled targets on this connector collection. They remain sensitive to individual photos and to the inclusion of large defects. The shape rules, sampling layout and thresholds still involve design choices. The separate experiment has no demonstrated transfer to other product types.

Compare `inventory_position_neural`, `boundary_fixed`, `boundary_gradient`, `socket_full` and `socket_selected`. To resume specific starts, repeat the optional seed flag.

```bash
python -m normal_parts.reciprocal_context_check --spatial --seed 42 --seed 7 --seed 13 "$CONNECTORS"
python -m unittest tests.test_reciprocal_boundary tests.test_reciprocal_socket
```
