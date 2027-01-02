# Which object is the wrong color?

A tray can contain an extra object next to a normal pin. The [position, shape and bend model](SHARED_SITE_BENDS.md) sometimes highlighted the familiar pin and missed the unusual object. In a review of large errors from the earlier shape model, photos 050, 051, 059 and 060 each had fewer than 100 correct pixels despite at least 968 actual defect pixels. We tested whether color could identify the affected material directly.

## Learning from healthy color examples

We ran the same count qualification on all five products. Only pushpins qualified for this comparison. The first 32 healthy training photos supply the [palette](normal_parts/shared_pigment.py) and a median background image. The next 64 supply examples for the [pixel classifier](normal_parts/shared_site_material.py).

* **Palette.** Divide each color channel into 64 levels. For each pixel, measure the distance to the nearest color seen at least once in the reference photos, then apply log of one plus that distance.
* **Learned.** Recolor the detected foreground in each healthy training photo with a randomly chosen tint, preserving some brightness variation and softening the boundary. Sample 512 changed pixels, the 512 original pixels at those locations and 512 healthy background pixels per photo. The network receives the color, difference from the median background, local contrast and distances to colors seen at least once, ten times and a hundred times. It also receives neighborhood averages of those measurements. The network therefore has access to the palette evidence too.

For each method, average scores over seven by seven neighborhoods and require a peak above the largest peak on 69 healthy validation trays. To draw the outline, retain connected regions whose three by three average exceeds half the limit and that contain a high-scoring point. The earlier component model stays the same in every comparison.

**Add** keeps the earlier mask and includes the new pixels. **First** uses the material outline alone wherever one is detected and otherwise retains the earlier mask. Neither rule sees the test defect type.

## Results on 310 real test photographs

Pairs show seeds 42 and 7. A hit means at least one correct pixel. Pooled scores include healthy false positives. Mean structural Dice gives each damaged tray equal weight.

| Method | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice | Structural hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 85.175 / 85.017% | 32.962 / 32.774% | 84.539 / 84.346% | 22.867 / 25.669% | 38 / 42 | 1 / 1 |
| Add palette | 85.176 / 85.017% | 51.227 / 50.020% | 84.698 / 84.506% | 44.875 / 46.945% | 59 / 63 | 2 / 2 |
| Palette first | 82.675 / 82.510% | 53.784 / 51.640% | 82.310 / 82.100% | 44.561 / 47.106% | 58 / 62 | 2 / 2 |
| Add learned | 85.165 / 85.001% | 50.449 / 51.431% | 84.681 / 84.507% | 41.567 / 46.246% | 55 / 61 | 3 / 3 |
| Learned first | 84.677 / 83.912% | 53.990 / 53.897% | 84.279 / 83.486% | 42.834 / 47.517% | 54 / 61 | 3 / 3 |

Adding the palette recovered 21 missed damaged trays per run. It retained every previous hit by construction and kept 78 of 91 logical hits. The learned addition recovered 17 / 19. Prioritizing the learned outline achieved the highest pooled structural Dice but reduced logical and combined Dice. The simpler addition is the stronger starting point for recovering individual defects while protecting the earlier logical results.

On the 81 damaged photos alone, the earlier model missed 23,581 / 22,982 defective pixels and highlighted 14,177 / 16,923 healthy pixels. Adding the palette recovered 7,463 / 7,464 defective pixels while adding 1,524 / 1,521 incorrect pixels. The following examples show why even a recovered hit needs an outline check. Both seeds gave the same overlap counts on these photos.

| Structural photo | Actual pixels | Correct before | Correct after adding palette |
|---|---:|---:|---:|
| 050 | 1,380 | 91 | 169 |
| 051 | 968 | 0 | 476 |
| 059 | 1,350 | 80 | 294 |
| 060 | 979 | 96 | 777 |

The palette itself uses no randomness. The two combined runs differ because the earlier network predictions differ. Color rarity can also flag harmless variation, and the foreground training examples do not represent every foreign object. Adding palette evidence still missed 22 / 18 damaged trays. These results are retrospective. The shared inspector remains unchanged, and the 85% structural target remains unmet in this experimental model.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_material_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_material_results.txt) lists the healthy modal count, training and validation matches and eligibility. Limits rows give the palette and classifier thresholds. Score rows list logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms, mean structural Dice, newly reached structural photos and previously reached structural photos lost. Dice values are percentages. Rows without add or first evaluate the new masks alone.

The full retraining report matched a repeat using independently generated baseline masks byte for byte. Both baseline scores matched the archived bend study.
