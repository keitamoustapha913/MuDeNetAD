# How much should the inspector trust a thin mark?

A narrow mark can be a nail or a normal packaging edge. The [previous inspector](SHARED_STROKE_RANK.md) learned to tell them apart, then gave three measurements equal weight. We now learn how much each one contributes to a good outline.

**All 550 real breakfast box masks stayed identical.** The new weights improved overlap on fresh simulated strokes on box patches in both runs. The other four products took part in a separate transfer experiment. Their full-photo scores carry forward.

## What the network learned

The stroke network proposes marks. A second network evaluates their shape and the colors on both sides. A final layer combines three measurements.

| Measurement | Previous exponent | Seed 42 | Seed 7 |
|---|---:|---:|---:|
| Sum of positive stroke scores | 1 | 1.149 | 1.239 |
| Inverse variance across the narrow axis | 1 | 0.117 | 0.730 |
| Probability from the second network | 1 | 1.734 | 1.032 |

The first run gave much less weight to narrowness. The difference between runs suggests that the best balance depends on the network proposing the marks.

We fit the weights on four simulated strokes per healthy training photo for the first 96 boxes. The layer adds the logarithms of the measurements with learned positive weights that sum to three. It compares each result with the largest score on unedited training images. A smooth approximation to this decision lets the optimizer improve average Dice per edited patch, including patches where the network proposed nothing. Training uses 150 Adam updates and a penalty equal to the sum of squared deviations from unit weights. Healthy validation photos contribute only to the final hard cutoff for this layer.

Without the penalty, healthy box 101 triggered a new alarm in run 7. A comparison of penalty strengths and smoothing settings informed the choice, so the real-photo result is retrospective. The regularized layer kept the [previous result on box 031](SHARED_STROKE_RANK.md). We compared every saved mask against a fresh fit of the scoring layers using the earlier stroke segmenter and cached upstream predictions.

## Does learning transfer across products?

We kept the same breakfast box stroke network for all five products. For each collection, we sampled four 96 by 96 crops per healthy training photo from the first 96 images. We used one crop per image for negative examples when refitting the mark classifier and all four for calibration. Another four crops per image received synthetic strokes. We evaluated independent edits and unedited crops on healthy validation photographs. A false alarm here means any mark on an unedited **patch**.

The table reports mean Dice in percent on simulated edits, weighted equally per visible edit. Each pair shows seeds 42 and 7. Each run also tested 1,220 unedited patches.

| What changes for each product | Mean Dice | Edits with overlap | Clean patches flagged |
|---|---:|---:|---:|
| Use box weights and box cutoff unchanged | 29.50 / 35.28 | 428 / 534 | 103 / 161 |
| Set a local cutoff, keep equal weights | 17.21 / 18.57 | 239 / 260 | 2 / 3 |
| Set a local cutoff, keep learned box weights | 18.15 / 23.52 | 251 / 325 | 2 / 4 |
| Refit weights and cutoff | 19.74 / 26.83 | 276 / 379 | 2 / 8 |
| Refit classifier and cutoff, keep equal weights | 23.06 / 26.23 | 318 / 362 | 0 / 10 |
| Refit classifier, weights and cutoff | **29.52 / 33.23** | **422 / 467** | **6 / 9** |

Reusing the box cutoff caused many false alarms. Learning both scoring steps with a local cutoff recovered more simulated defects than changing the cutoff alone. It also raised the number of false alarms. The broader transfer method stays experimental.

| Product | Box classifier and equal weights with local cutoff | Both scoring steps refit with local cutoff |
|---|---:|---:|
| Juice bottle | 17.111 / 17.010 | 30.127 / 39.313 |
| Breakfast box | 57.107 / 64.297 | 57.247 / 63.673 |
| Screw bag | 10.417 / 9.118 | 20.458 / 25.660 |
| Pushpins | 0.982 / 0.329 | 34.222 / 33.608 |
| Splicing connectors | 1.519 / 3.133 | 3.959 / 3.412 |

Pushpins gained the most. Connectors remained difficult. For boxes alone, keeping the full-photo cutoff and changing just the weights improved fresh simulated Dice from 44.430 / 58.571% to 52.782 / 60.152%, with no alarms on 248 unedited validation patches in either run.

Five of the 1,220 synthetic edits in run 7 disappeared when the mask was subsampled to the network's half-resolution grid. The exercise excluded these empty targets. All 1,220 edits remained visible in run 42. The same issue removed four and two box training edits. This is a limitation of the evaluation and a reason to check full-resolution supervision for very thin defects. A simulated line does not establish detection of actual scratches or foreign material.

## Reproduction

The [new inspector](normal_parts/shared_stroke_weights.py) changes scoring only where the previous stroke network exists. It preserves any nonempty upstream warning. The [report](normal_parts/shared_stroke_weights_report.py) can regenerate the upstream detector from the five roots. The recorded comparison reused saved segmenter weights and candidate measurements. A second run reproduced all shared rows.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_stroke_weights_report \
    "$seed" ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Run 42](shared_stroke_weights_42.txt) and [run 7](shared_stroke_weights_7.txt) give seed, collection and method. Benchmark rows give logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean structural Dice. Exercise rows give visible edits, hits, mean Dice, clean patches and false alarms. The `unconstrained` comparison removes the penalty while retaining positive weights with a fixed sum.
