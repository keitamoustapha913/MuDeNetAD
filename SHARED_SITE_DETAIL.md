# Do small brightness changes help the network locate damage?

The [earlier network](SHARED_SITE_EDITS.md) saw a silhouette of each part. Thin, weakly colored features can disappear when the photo becomes a silhouette. This experiment restores brightness measurements while keeping the same training photos, simulated cuts and evaluation photos.

## What the network sees

We used the same healthy count check on all five products. Only pushpins qualified. Each of the 15 positions learned from the 96 healthy training photos supplies a 32 by 32 silhouette. We also [sample brightness](normal_parts/shared_site_detail.py) at 64 by 64 within each position and subtract the median training image for that position. This captures changes relative to the typical background.

All four versions use the same five input channels. The first is the silhouette. The other four start with zero weights. Each version receives identical random edits and initial predictions for a given seed.

* **Control** fills the extra channels with zeros. Its complete report reproduced the previous single-channel result.
* **Mean** averages each two by two group of brightness samples and repeats the average four times.
* **Fine** keeps the four samples separate.
* **Foreground** scales the four samples by the silhouette coverage at each location. We added this comparison after inspecting the first results.

A simulated vacancy sets every input to zero. A simulated surplus keeps the brighter or darker deviation with the greater absolute value at each sample. A cut erases brightness on the same side of the cut as the removed material. The target still covers only removed silhouette pixels. The network cannot learn to draw an omitted extension directly from these targets.

We reused the dedicated loss, 700 training batches and healthy validation alarm calibration from the earlier study. Synthetic Dice measures sharp cuts on validation crops that also supplied calibration data. Real scores use the union of vacancy, surplus and partial damage predictions on 310 test photos. Each pair shows seeds 42 and 7. A hit requires one correct pixel.

## Results

| Input | Simulated cut Dice | Real logical Dice | Real structural Dice | Logical hits of 91 | Structural hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Control | 13.546 / 12.084% | 85.117 / 84.971% | 23.273 / 26.396% | 78 / 77 | 15 / 14 | 13 / 4 |
| Mean | 29.510 / 26.378% | 16.834 / 16.485% | 8.143 / 9.390% | 42 / 45 | 18 / 19 | 14 / 7 |
| Fine | 33.878 / 24.085% | 17.772 / 17.565% | 9.236 / 8.333% | 43 / 45 | 16 / 19 | 6 / 8 |
| Foreground | 15.388 / 10.552% | 85.054 / 85.000% | 21.477 / 26.588% | 78 / 77 | 15 / 14 | 10 / 4 |

Full-position brightness made simulated cuts easier to draw. It also caused a large drop on real trays. Even the partial damage output alone missed every real damaged area in both full-position variants. The structural hits in those rows came from vacancy or surplus predictions.

Simulated cuts leave a patch of perfectly zero brightness deviations, a cue unrelated to the shape of the missing material. Removing background information restored logical performance to within 0.07 percentage points of the control. This implicates background information but does not isolate a particular visual cue. Foreground weighting also suppresses weakly colored features. A useful follow-up would keep the background intact during edits and independently test a target that includes thin extensions.

We retained the existing shared inspector. This retrospective comparison tests one eligible category and provides no evidence of improved damage localization across products.

## Reproduction

Each [report](shared_site_detail_results.txt) matched an independent repeat byte for byte. The row definitions follow the [previous study](SHARED_SITE_EDITS.md#reproduction).

```sh
for mode in control mean fine foreground; do
  echo "$mode"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_edits_report \
    --detail "$mode" dedicated /data/juice_bottle /data/breakfast_box /data/screw_bag \
    /data/pushpins /data/splicing_connectors
done
```
