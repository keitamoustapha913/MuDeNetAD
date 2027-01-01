# Can one network find thin defects across all five products?

The [earlier study](SHARED_FILAMENTS.md) applied its network only when a material and inventory model had qualified, and only on previously empty predictions. This study removes both restrictions to measure how much the network can do by itself.

We trained a single network per seed on 4,800 synthetic patches sampled from a pool of 480 healthy photos, the first 96 per collection. The same weights scanned all 1,568 test photos. There is no product classifier or fallback inspector. For each collection we estimated the usual response at each position and set score limits from its own healthy training and validation images. All five collections contributed training data. This tests shared weights across known products. Transfer to an unseen product remains untested.

## Standalone results

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel touched an annotated defect. Wrong locations count defective photos where the detector highlighted something but missed the defect entirely. Healthy alarms count clean photos with any prediction. These counts describe the standalone network. They cannot establish how many additional misses it would recover in the full inspector.

| Product | Logical hits | Damage hits | Wrong locations | Healthy alarms | Structural Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 11 / 37 | 2 / 8 | 13 / 13 | 4 / 4 | 0.042 / 0.858% |
| Breakfast box | 1 / 1 | 3 / 2 | 2 / 0 | 0 / 0 | 0.038 / 0.018% |
| Screw bag | 0 / 0 | 0 / 1 | 0 / 3 | 1 / 2 | 0.000 / 0.490% |
| Pushpins | 0 / 3 | 0 / 1 | 0 / 8 | 0 / 3 | 0.000 / 2.809% |
| Splicing connectors | 2 / 3 | 0 / 1 | 1 / 3 | 0 / 3 | 0.000 / 0.269% |

## Does connected evidence help?

| Method | Logical hits / 561 | Damage hits / 432 | Wrong locations | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Peak | 0 / 7 | 0 / 2 | 0 / 2 | 0 / 2 |
| Strong | 0 / 2 | 0 / 1 | 0 / 5 | 0 / 4 |
| Local | 14 / 43 | 5 / 12 | 16 / 22 | 5 / 8 |
| Complete | 14 / 44 | 5 / 13 | 16 / 27 | 5 / 12 |
Peak uses the highest individual response. Strong uses connected high responses. Local compares connected responses against the normal range around each position. Complete combines Strong and Local. The [calibration rules](SHARED_FILAMENTS.md) match the previous experiment.

Local accounted for almost all the hits. In seed 7 adding Strong picked up one more physical and one more logical case at the cost of four more healthy alarms and five more misplaced predictions. Even the best structural Dice in the complete rows was below 3%. The network was trained to outline strokes. It has no objective for inferring which component is missing or what area a changed relationship should cover. A tiny overlap with a large logical mask alone provides little evidence of such reasoning.

Keep this experiment separate from the shared inspector. The next comparison should teach a network to predict whole components from their surroundings and score the area of each violation. The current comparison changes training mix and eligibility together, so it cannot isolate the effect of pooling training images. Benchmark observations guided development.

## Reproduction

The [evaluation](normal_parts/shared_strokes.py) uses the product order below. Report fields give seed, collection, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and wrong locations for logical and physical defects. Dice is in percent, rounded to three decimals.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_strokes_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_strokes_42.txt) · [Seed 7 report](shared_strokes_7.txt)
