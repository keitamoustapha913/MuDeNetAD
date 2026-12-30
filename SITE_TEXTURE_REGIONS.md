# What belongs in each part of the box?

A box can contain the expected number of items while having the wrong mix. It can also contain unfamiliar material in just one compartment. A broad warning over half a box can cover the defect while also highlighting thousands of healthy pixels. We tested these problems separately after the [size and color checks](SITE_SPAN_VOTES.md).

## Counting types within a region

The [local mixture experiment](normal_parts/site_local_mix.py) searches for recurring peaks in healthy photos. The weakest expected peak must generally be stronger than the strongest spare. We compare the 10th and 90th percentiles respectively. At least 90% of expected peaks must land in the same learned region. Only breakfast boxes qualified. The search found three peaks, with 99.81% of their locations in one region.

AreaNet learns where to find the items from confident training examples. A second network groups their colors and textures into two types, rewarding a stable count across real sets. The learned split must beat a model trained with shuffled items on healthy validation images. In two runs, the learned two-to-one mix appeared in 57 and 61 of 62 validation boxes. The shuffled controls scored 26 and 36. The class numbers can swap between runs.

Using the original peak locations with higher-resolution texture measurements reached 60 of 62 twice. However, applying a warning above the largest healthy mixture error with those locations added one healthy alarm in each run. Healthy validation agreement alone did not establish reliable localization.

We retained the learned locations and the `healthy_mix` fallback. When the expected total count is present and the mixture error exceeds all training and validation errors, it fills an empty prediction with the area spanned by the training locations plus the learned radius. This recovered five logical cases per run without additional healthy alarms. This is a coarse indication of where the mix was wrong. It cannot identify which particular item should have been different.

## Separating neighboring materials

The [texture experiment](normal_parts/site_texture_regions.py) finds areas that repeatedly contain strong colors and checks for a change in texture within each area. It splits a region only when each side covers more than one fifth of the original. The training images yielded two large areas on boxes. A texture change divided one into two, giving three regions.

We train the same patch classifier on the interiors of the discovered regions and background. There are no product names or supplied coordinates. A class must average more than 50% confidence in its own region on every healthy training and validation photo. We compare the weakest healthy confidence with a more conservative cutoff at 90% of that minimum. When confidence falls below the cutoff, the detector highlights the affected region. Only breakfast boxes produced warnings.

## Results

Pairs show seeds 42 and 7. All Dice scores are percentages. These are experimental results with fewer manual rules, separate from the hybrid benchmark.

| Breakfast box experiment | Logical | Structural | Combined | Defective photos with overlap |
|---|---:|---:|---:|---:|
| Previous checks | 55.404 / 56.410 | 48.167 / 46.101 | 54.518 / 54.775 | 83 / 82 |
| Learned item mix | 60.119 / 61.106 | 48.167 / 46.101 | 58.361 / 58.599 | 88 / 87 |
| Classifier without subdivision, conservative cutoff | 63.301 / 63.574 | 48.167 / 46.101 | 60.981 / 60.635 | 88 / 87 |
| Subdivision, minimum cutoff first | 68.099 / 68.586 | 65.441 / 66.590 | 68.175 / 68.784 | 103 / 100 |
| Subdivision, conservative cutoff first | 69.249 / 69.645 | 68.036 / 66.507 | 69.742 / 69.617 | 101 / 100 |

The conservative version improved pooled logical and combined Dice in both runs. It lost two overlaps compared with the minimum cutoff in the first run. Giving each damaged box equal weight, structural Dice was still only 20.576 / 19.546%. Each run overlapped just 28 of 90 damaged boxes. Large defects dominate the pooled result.

| Five products pooled | Logical | Structural | Combined | Mean combined per defective photo |
|---|---:|---:|---:|---:|
| Previous checks | 72.180 / 70.739 | 34.677 / 35.805 | 68.730 / 67.130 | 36.620 / 35.988 |
| Learned item mix | 73.141 / 71.711 | 34.677 / 35.805 | 69.621 / 68.025 | 37.067 / 36.435 |
| Conservative texture warning first | 75.385 / 73.774 | 44.564 / 45.754 | 72.638 / 70.914 | 38.601 / 37.985 |

The two changes together increased overlap from 593 / 588 to 611 / 606 of 993 defective photos. Healthy alarms stayed at 55 / 49 out of 575. The other four products were unchanged. We designed the search, split and confidence rules manually and investigated errors on this benchmark. This is retrospective evidence. An independent evaluation remains necessary.

## Reproduction

Run the following command for all stages. Use `--mixture` in place of `--textures` to isolate the first change. The texture report starts with the healthy mixture fallback and compares filling empty predictions with giving the new warning priority. The final column is `margin_first`. To repeat the unsplit control, pass `subdivide=False` to `texture.compare` in the same evaluation.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --textures .artifacts/cross/breakfast_box ~/Downloads/juice_bottle .artifacts/cross/screw_bag .artifacts/five/{splicing_connectors,pushpins}
```

We reloaded the original photographs, refitted the texture classifier and combined its predictions with the stored per-photo mixture counts. Predicted, annotated and overlapping pixel counts matched the first texture evaluation for every policy, photo and seed. The unsplit control also reproduced both reported scores.
