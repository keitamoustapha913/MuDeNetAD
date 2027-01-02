# What happens to a line that falls between sampled pixels?

The [stroke weighting experiment](SHARED_STROKE_WEIGHTS.md) discarded five artificial lines in the second run because their masks were empty after sampling every other row and column. The original photographs still contained the lines. A network trained on the sampled mask can receive a background label at every output location for such a photo.

We retained **all 1,220 edits per run** and scored every method against the original pixels. The five formerly excluded lines had some overlap even with the original predictions. Empty sampled targets identified a problem with supervision and evaluation. They did not prove that the detector missed those five lines.

## Teaching the network to draw at full resolution

For each two by two block, the new network predicts four values. Each one describes a different pixel in the original image. It sees the frozen stroke network's features and score, plus color and local contrast at each of the four positions. We rearrange its four outputs into their original positions.

We trained a matched control with the same inputs, starting weights, 3,000 artificial edits, loss and optimizer. All four outputs in that control were asked to predict the same top-left pixel. This isolates the effect of teaching each output its own position. Both models used the first 96 healthy breakfast box photos. We applied the same trained weights to all five collections.

## Results on simulated lines

Each pair gives mean Dice in percent for seeds 42 and 7. These are raw patch predictions before filtering. The original method upsamples a binary mask. The two new models threshold their full-resolution scores at zero.

| Product | Original | Repeated sampled target | Four distinct targets |
|---|---:|---:|---:|
| Juice bottle | 44.978 / 44.835 | 45.432 / 46.944 | 48.403 / 50.334 |
| Breakfast box | 64.835 / 62.124 | 65.308 / 63.642 | 70.671 / 68.328 |
| Screw bag | 31.540 / 29.044 | 31.826 / 29.189 | 32.491 / 31.042 |
| Pushpins | 36.794 / 33.110 | 36.191 / 35.088 | 36.253 / 37.796 |
| Splicing connectors | 15.162 / 14.777 | 16.511 / 16.124 | 15.937 / 17.172 |
| **All edits** | **38.65 / 36.68** | **39.02 / 38.10** | **40.66 / 40.84** |

The four-target model improved mean overlap against the matched control in nine of ten comparisons. It also missed more edits entirely than the original method. Its raw predictions touched 1,120 / 1,118 edits against 1,136 / 1,172 previously. All models produced many responses on clean patches, particularly outside the training collection. These scores do not establish that the models can reliably raise new warnings.

## What changed on real photos?

We use the new network to extend an existing warning. The warning must survive an exact round trip through the coarse grid and consist of entire connected positive regions of the stroke network. This tests mask agreement and cannot prove which earlier stage produced a warning. A separate set of 384 simulated edits on healthy training photos determines the growth cutoff by mean Dice. We only add connected regions touching the old prediction. Empty warnings remain empty.

| Photo and seed | Previous Dice | One-pixel dilation | Learned extension | Correct / incorrect pixels added by learned extension |
|---|---:|---:|---:|---:|
| Box 003, seed 42 | 35.35% | 45.21% | 40.43% | 15 / 3 |
| Box 031, seed 42 | 78.28% | 87.66% | 84.48% | 60 / 0 |
| Box 031, seed 7 | 73.33% | 86.35% | 74.36% | 9 / 0 |

One-pixel dilation gave better Dice in all three cases. Across those warnings it added 333 correct pixels and 119 incorrect pixels. The learned extension added 84 correct pixels and three incorrect pixels. We kept the learned extension because it followed the artificial box outlines more accurately in both runs and introduced fewer incorrect pixels on the real photos. On simulated box edits the learned extension scored 66.361 / 63.119%, compared with 57.918 / 54.020% for dilation. Across all five collections it fell below the original raw masks in the first run.

The remaining 547 box masks stayed identical. Mean structural Dice per damaged box rose from 70.991 / 68.835% to 71.116 / 68.846%. An independent recount put pooled structural Dice at 89.113 / 88.998%. Detection counts and healthy alarms did not change. The other four products retain their earlier full-photo results. Benchmark observations guided this design. Three changed masks are weak evidence for generalization.

## Reproduction

The recorded experiment reused the frozen stroke segmenter and the [previous inspector's](normal_parts/shared_stroke_weights.py) saved predictions. A separate fit reproduced the full-resolution network parameters exactly and matched every reported output mask. To rebuild the preceding inspector as well, run from the project root.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_stroke_detail_report \
    "$seed" ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Run 42](shared_stroke_detail_42.txt) and [run 7](shared_stroke_detail_7.txt) give seed, collection and method. The first five rows give logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean structural Dice. Edit rows give edits, hits, mean Dice, targets lost by sampling and hits on those lost targets. Clean rows give patch count, patches with any positive response and mean highlighted pixels. Each collection uses four edited and four clean crops per validation photo. The patch study evaluates raw responses without the full inspector's alarm checks.
