# Can an outline network transfer to a different product?

The [hybrid detector](SITE_ENDPOINT_SEARCH.md#complete-five-product-verification) overlaps all logical defects but uses several specialized reviews. This experiment asks a separate question. Can a network trained on changes in four products find anomalous areas in a fifth product using only healthy reference photos from that product?

We rotated the held-out product through all five collections. All folds use the same code and settings. The network never receives a product name, annotated component coordinates, a real defect training image or a target-product update. Each target still contributes its own healthy appearance model and calibration examples. The benchmark has informed development, so this is not a blind test.

## Learning from normal variation

The [shared classifier](normal_parts/site_transfer_residual.py) divides each photo into a 32 by 32 grid. Each patch supplies six measurements, the mean and standard deviation of each color channel. We compare two kinds of evidence.

* Local deviation measures how much a patch differs from its usual appearance at that position.
* Contextual deviation measures what remains unexplained after reconstructing the grid from patterns of joint variation across healthy photos. The [spectral model](SITE_SPECTRAL_CONTEXT.md) uses its analytic gain with strength 0.25. Two refinement passes limit how much a large local mismatch can influence its own prediction.

The last 64 reference photos estimate a separate root mean square deviation for every measurement and position. Earlier photos fit the reference. We divide absolute deviations by their scale with a floor of 0.15 and apply log(1 + x).

For each source product we first reserve the final 48 healthy training photographs outside reference fitting. We create three edited copies per photograph, varying the location and shape of the edited region. The edits change color and texture, move a patch within the photo or substitute the same location from another healthy photo. We label the edited footprint even when the substitution looks similar. These are edits of patch measurements. The original 48 photographs supply unedited controls.

The convolutional classifier sees local evidence alone or both kinds of evidence. It trains for 240 updates, alternating the four source products. We repeat the comparison with seeds 42 and 7. Healthy validation photos from the held-out product set the alarm threshold.

## Is the classifier looking in the right place?

We budget 102 of 1,024 patches per photo and measure what fraction of the annotated pixels fall in the top-scoring patches. Ties share the remaining budget. This is a ranking diagnostic, separate from Dice. Pairs show seeds 42 and 7.

| Evidence | Logical recall | Structural recall | Combined recall |
|---|---:|---:|---:|
| Local score alone | 27.43% | 31.98% | 29.41% |
| Contextual score alone | 34.23% | 48.14% | 40.28% |
| Network using local evidence | 29.22 / 28.70% | 31.83 / 30.60% | 30.35 / 29.52% |
| Network using both | 34.44 / 36.07% | 46.05 / 48.55% | 39.49 / 41.50% |

Adding context to the neural input helped on average. The non-neural contextual score remained competitive. For a structural connector defect, the combined network covered 59.43 / 62.56% of the annotated area on average at this budget. For a logical screw bag it covered only 11.04 / 14.16%, close to the fraction of the image allowed.

## Separating alarm confidence from outline extent

Requiring every marked cell to exceed the strongest healthy validation score marked only 1.67 / 1.38 million pixels across the 993 defective photos. The annotations cover 23.84 million. The threshold is useful for admitting an alarm but too strict for outlining it. We kept each above-threshold peak and grew it through connected cells with a positive classifier logit. We used eight-neighbor connectivity. No growth can occur on a previously blank image.

| Combined network | Logical pooled Dice | Structural pooled Dice | Combined pooled Dice | Mean combined Dice | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|---:|
| Peak threshold | 11.32 / 9.59% | 11.32 / 9.47% | 11.32 / 9.58% | 7.30 / 6.45% | 12 / 11 |
| Grown peak | 25.60 / 26.05% | 17.99 / 16.74% | 24.94 / 25.25% | 9.91 / 9.55% | 12 / 11 |
| Grown peaks at three scales | 27.11 / 26.66% | 16.45 / 15.83% | 26.16 / 25.71% | 10.52 / 9.88% | 27 / 27 |

The three scales use square averages of widths 1, 3 and 7 cells, with a separate healthy maximum for each. The extra alarms cost more than twice as many healthy warnings. With single-scale growth, the paired mean combined Dice gain was 2.61 / 3.11 percentage points. Resampling the 993 defective photos with replacement 2,000 times using seed 59 gave 95% percentile intervals of 1.87–3.40 and 2.31–3.95 points. These intervals describe variation among these photos, not transfer to unseen industries.

## Where the shared rule fails

| Held-out product | Local network, grown peak Dice | Combined network, grown peak Dice |
|---|---:|---:|
| Juice bottle | 24.41 / 25.52% | 54.03 / 55.01% |
| Breakfast box | 43.05 / 43.43% | 34.05 / 32.47% |
| Screw bag | 0.00 / 0.00% | 0.11 / 0.42% |
| Splicing connectors | 6.03 / 5.49% | 14.09 / 15.49% |
| Pushpins | 0.90 / 1.06% | 0.28 / 0.36% |

The union of the two grown masks reached 26.75 / 27.27% combined Dice with 24 / 20 healthy alarms. Requiring at least one overlapping pixel before keeping the union reduced this to 21.67 / 21.92% and 1 / 2 alarms. We did not add any of these masks to the hybrid detector.

The combined network with single-scale growth overlapped only 152 / 147 of 993 defective photos. Accurate outlines cannot repair missing alarms. A fixed grid also struggles to represent components that can move independently. The next comparison should test correspondence between detected items instead of assuming that the same cell contains the same item.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order. The [evaluation](normal_parts/site_transfer_residual_check.py) counts exact working-resolution pixels by grouping them according to their nearest grid cell. Healthy predictions contribute to pooled Dice.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_transfer_residual_check "${roots[@]}"
python -m unittest tests.test_site_transfer_residual tests.test_site_spectral_context
```

We refit both classifiers for all ten product and seed combinations using cached normal reference features. Predicted, annotated and overlapping pixel counts matched the earlier runs for all raw and grown single-scale outputs, including both union controls.
