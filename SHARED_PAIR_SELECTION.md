# Which two parts belong together?

After [learning attachment positions](SHARED_CONTACTS.md), two of the three largest structural errors were extra connector ends. The prior model missed all 7,795 and 7,784 annotated pixels respectively. The earlier pair check generally stopped when it found more than two substantial regions. In one photo the extra object was larger than either correct end.

## Training with healthy measurements

1. Reuse the [texture network](SHARED_TEXTURE_BODY.md) to find foreground. Suppress narrow connections with a square opening based on the median healthy path thickness. This gives a seven-pixel square at half resolution.
2. Measure the location, width, height, area and average color channel range of each remaining region. Use the largest third-region area seen in healthy training and validation photos as the noise threshold. Require two regions above that threshold in at least 80% of each healthy split.
3. For each eligible healthy pair, take a region measurement from a different healthy photo and randomly place its center so the bounding box fits in the frame. Repeat eight times. This creates artificial groups of three measurements. No image is rendered and overlaps are possible.
4. For every candidate pair, compute the average and absolute difference of each measurement. A shared network with 32 hidden units scores each pair independently using the same weights. Cross-entropy rewards ranking the original pair highest. The features do not include candidate indices. Controls rank by combined area, normalized distance between centers or a network trained with random targets.
5. On real photos with three or more regions above the noise threshold, keep the highest scoring pair and highlight the other regions. Otherwise retain the previous attachment result.

The healthy pair search ran on all five collections. Only connectors qualified. The other four retain archived scores. The decision to look for a pair, the foreground processing and the synthetic placement distribution are engineered. Test errors informed the research. The main inspector is unchanged.

## Can it select a pair?

Each seed gives 480 synthetic validation groups from 60 healthy validation images, with no validation measurements used in the network loss. A correct selection requires the true pair to score strictly above both alternatives. These groups reuse images and are not independent test photos.

| Pair selection method | Seed 42 | Seed 7 |
|---|---:|---:|
| Largest combined area | 210 / 480 | 222 / 480 |
| Greatest separation | 338 / 480 | 345 / 480 |
| Random training targets | 127 / 480 | 161 / 480 |
| Learned pair | 455 / 480 | 472 / 480 |

The advantage over distance on synthetic measurements did not carry over to the real benchmark. The learned and distance rankings gave identical aggregate scores on real photos. Both found the two extra ends. The largest-area rule selected the wrong pair in the image where the extra end was larger than either correct end.

## How should the new prediction interact with earlier warnings?

Always replacing prior results made logical localization worse. In one photo, the earlier model correctly highlighted the entire image for an unusually short span. A small additional region displaced that prediction. We therefore also tested filling only empty predictions and requiring the new warning area to exceed 1.5 times the noise threshold. These alternatives were added after reviewing test failures.

Pairs below show seeds 42 and 7 on the same connector photos. A hit requires at least one correctly highlighted pixel.

| Method | Logical Dice | Logical hits of 108 | Structural Dice | Physical hits of 85 | Combined Dice | Healthy alarms of 119 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 91.360 / 91.381% | 103 / 103 | 75.370 / 73.657% | 38 / 40 | 90.596 / 90.544% | 0 / 1 |
| Replace, largest pair | 88.788 / 88.590% | 106 / 106 | 77.090 / 75.526% | 42 / 43 | 88.192 / 87.944% | 0 / 2 |
| Replace, learned pair or distance | 88.788 / 88.590% | 106 / 106 | 80.096 / 78.504% | 43 / 44 | 88.344 / 88.095% | 0 / 2 |
| Fill empty predictions, learned pair | 91.391 / 91.402% | 106 / 106 | 80.096 / 77.985% | 43 / 44 | 90.826 / 90.750% | 0 / 2 |
| Fill with extra area margin | 91.377 / 91.402% | 104 / 105 | 80.096 / 78.159% | 43 / 44 | 90.813 / 90.755% | 0 / 1 |

We prefer filling empty predictions for logical coverage. This raised mean logical Dice per photo from 72.471 / 72.562% to 74.325 / 74.289%. Mean physical Dice rose from 33.514 / 33.549% to 38.094 / 37.223%. The extra margin avoided one additional healthy alarm but lost two and one logical hits respectively. Some extra regions correspond to overlapping wire segments, so a hit does not establish correct identification of the defect type. The preferred method still missed 42 / 41 damaged products and fell short of the 85% structural target.

## Reproduction

The [saved report](shared_pair_selection_results.txt) follows the [earlier conventions](SHARED_CONTACTS.md#reproduction). Synthetic rows give opening size, noise area as a fraction of the frame, successful selections and total trials. Changed rows compare against the learned attachment model. The preferred method is named `fill_empty`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_pair_selection_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_pair_selection_results.txt -
```
