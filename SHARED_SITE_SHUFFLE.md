# Can the network learn which extra shape looks unfamiliar?

The [previous experiment](SHARED_SITE_SOLIDITY.md) measured how fully a colored object fills a rubber band stretched around it. A network trained on shuffled silhouettes matched that rule pixel for pixel on all 310 pushpin photos in each run when paired with a count check. Only four photos changed relative to the earlier [border model](SHARED_SITE_GROWTH.md). This replaces a hand-designed shape comparison in an experiment and leaves the shared inspector unchanged.

## How it learns

Imagine cutting a picture of a healthy object into vertical strips and shuffling them. The pieces contain exactly the same amount of material, but the object loses its usual shape. We trained a small network to tell intact and shuffled pictures apart.

1. Use the same healthy count screen across five products. Only pushpins consistently gave the same number of separated colorful objects in every sampled training and validation photo.
2. Align the long axis of each object. Train with both possible directions from 1,440 healthy silhouettes across 96 photos. Shuffle only occupied columns. The network sees neither the product name nor the location of the object.
3. Average the two orientation scores. Use the highest score among 1,035 healthy validation silhouettes as the alarm threshold.
4. On photos with extra objects, ask whether setting aside all unfamiliar shapes leaves the usual count learned from healthy photos. If so, highlight just those shapes. Otherwise retain the earlier prediction.

The network uses neither a solidity measurement nor the previous healthy area interval. The screen, segmentation, alignment, choice of synthetic edits, count check and decision to replace an outline remain engineered.

## What went wrong without the count check?

On crowded trays, touching pins can form an unfamiliar shape. Replacing the warning with just these shapes discards other relevant pixels. The count check changed seven predictions compared with the network alone in each run. Training with simulated overlaps as additional intact examples also helped, but the second run still lost logical accuracy.

| Comparison | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Border model | 85.176 / 85.017% | 63.538 / 60.467% | 84.873 / 84.657% |
| Hand-designed shape rule | 85.176 / 85.017% | 66.200 / 62.789% | 84.921 / 84.704% |
| Mean silhouette with count check | 85.159 / 85.001% | 63.538 / 60.467% | 84.856 / 84.640% |
| Shuffle network alone on surplus trays | 83.218 / 83.053% | 66.200 / 62.789% | 82.985 / 82.763% |
| Shuffle network trained with overlaps | 85.176 / 84.563% | 66.200 / 62.789% | 84.921 / 84.256% |
| Shuffle network with count check | **85.176 / 85.017%** | **66.200 / 62.789%** | **84.921 / 84.704%** |

Pairs show seeds 42 and 7. The network with the count check kept the same 78 of 91 logical hits, 59 / 63 of 81 structural hits and two healthy alarms per run. It removed 2,620 / 2,605 incorrect pixels on damaged trays relative to the border model. The mean silhouette with the same count check recovered none of this structural gain.

The remaining 22 / 18 missed damaged trays warrant an investigation of cases without separate extra objects. We introduced the count and overlap comparisons after reviewing benchmark errors. The evidence is retrospective and limited to one eligible product.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_shuffle_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_shuffle_results.txt) uses the [previous score columns](SHARED_SITE_SOLIDITY.md#reproduction). Limits list crop side, training and validation silhouette counts, then thresholds for the mean, network and overlap-trained network. Differences count final masks differing from the count-checked network for the hand-designed rule, the border model and the unchecked network, respectively. An appended `_add` keeps the earlier pixels as well. Two training runs using independently generated baseline masks produced byte-identical reports.
