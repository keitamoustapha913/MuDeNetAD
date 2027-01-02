# Was the right outline ranked too low?

The [exterior predictor](SHARED_SITE_COMPLETION.md) produced one candidate outline per detected part, then picked the most suspicious part. We kept every candidate and checked whether a different choice could have located more damage.

## How much could better selection recover?

Both runs produced an overlapping candidate somewhere on **38 of 81** damaged trays. On the other 43 trays even perfect selection would miss the defect. The original score already put an overlapping candidate first on 37 / 34 trays and in the first three on all 38. The upper bound on mean structural Dice from choosing one of these outlines per photo was only 19.570 / 19.635%. We used annotations to calculate these bounds after prediction. They are diagnostic results, unavailable to the detector.

| Original selection stage | Seed 42 | Seed 7 |
|---|---:|---:|
| Damaged photos with any overlapping candidate | 38 | 38 |
| Overlap among the first three | 38 | 38 |
| Top candidate overlaps | 37 | 34 |
| Still overlaps after healthy calibration | 3 | 4 |

Improved ranking alone can add at most one or four hits before calibration. The alarm discards many useful candidates. New outlines must also reach the 43 photos that none of the candidates cover.

## Learning a score from healthy parts

We used the same five-product qualification as the earlier study. Only pushpins qualified. Each of the 1,440 healthy training components supplies two views of the recurring exterior region. We split the samples by horizontal coordinate in the aligned crop and rotate one end by a half turn. Each sample includes brightness and contrast with nearby pixels above and below it.

The [ranking network](normal_parts/shared_site_rank.py) learns to recognize a healthy extension. We estimate which end has weaker average contrast, then simulate shortening by replacing an outer portion of the stronger end with samples from a shuffled weak end. The cut varies from 30% to 100% of the horizontal span. The score for a part is high when neither end looks intact.

* **Previous** measures missing brightness weighted by the fourth power of the predicted probability.
* **Brightness** ranks parts by how little contrast is visible at the stronger end.
* **Learned** rewards the higher scoring end of each healthy example and penalizes the simulated shortened end.
* **Guided** rewards the higher contrast end of the healthy example, which prevents the model from choosing the background end as its positive example. This provisional label can be wrong.

We added guided training after the first learned score varied sharply between seeds. Each method uses the highest score across the 69 healthy validation trays as its alarm limit. All methods use identical candidates within a seed. Neither the per-photo overlap counts nor the test annotations enter selection.

## Results on real trays

Pairs show seeds 42 and 7. A hit requires one overlapping pixel. Structural Dice includes false positives on healthy trays.

| Method | Hits before calibration | Hits after calibration | Structural Dice after calibration | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Previous | 37 / 34 | 3 / 4 | 1.661 / 2.017% | 0 / 0 |
| Brightness | 10 / 10 | 0 / 0 | 0 / 0% | 1 / 1 |
| Learned | 30 / 3 | 9 / 0 | 3.522 / 0% | 1 / 1 |
| Guided | 26 / 29 | 0 / 1 | 0 / 0.516% | 0 / 0 |

Guidance narrowed the difference in uncalibrated hits from 27 to 3 across these two seeds. Neither new method consistently improved calibrated localization. The shared inspector stays unchanged. The next experiment should test which defects lie outside the recurring exterior region and which are lost when already bright pixels are removed from the outline. These are retrospective findings on one eligible product.

## Reproduction

Two independent runs of the [evaluation](normal_parts/shared_site_rank_report.py) produced identical [reports](shared_site_rank_results.txt). The previous model's four score rows matched the archived study.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_rank_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

Qualification, coverage and score rows use the [exterior report format](SHARED_SITE_COMPLETION.md#reproduction). Rank rows give counts with overlap among the first one, three, five and all candidates followed by the best possible mean per-photo structural Dice for one candidate per photo.
