# Searching the whole image for unexpected objects

The earlier [outline selector](CLOSED_EDGES.md#can-one-network-choose-the-outline) received multiple candidates on only 51 of 575 simulated defects. Even a perfect selector could not recover the other 524. This experiment moves the learning step earlier. A [convolutional network](normal_parts/dense_paste.py) predicts a score at every point on a half-resolution grid. It needs no outline, known part position, product name or earlier alarm at inference.

## What the network sees

We used the previous experiment's normal training photographs and pasted regions. The synthetic training process still uses closed outlines to make masks. One view contains a pasted object and another comes from the original photo. The edited crop is centered near the object with a random shift. The original crop comes from a random location. Each is 64 by 64 pixels at half scale. Training alternates products, samples 12 views per step and flips them horizontally or vertically. All five products share the same weights and batch normalization statistics.

The network sees color and the difference between each color channel and a smoothed copy. It combines information at three scales and learns from binary cross-entropy and a soft Dice loss. During evaluation the network sees the entire photograph. We smooth the resulting score map, find its strongest point and select its connected region. The region uses a zero logit cutoff or one logit below the peak, whichever is lower. The mask is resized to the 640-pixel long-edge annotation grid.

We report two decisions separately.

- **Proposal** always returns the region around the strongest point. This measures the ability to find a defect when asked to point somewhere. It gives a prediction even on a clean photo.
- **Calibrated** returns that region only if its peak exceeds the largest peak on the product's unedited normal validation photos. A rejected defect receives zero Dice. Calibration uses no defect annotations.

## Controls

The edited test photos use the same generator, order and random seed as the outline comparison. The [audit](normal_parts/dense_paste_results.py) checks every image identifier and target area against that study and validates intersection counts. We also evaluate a version of each edit that restores the original photograph outside a 15-pixel margin around the pasted region. This preserves the object, shadow and nearby blur while removing the global smoothing cue. The synthetic mask defines that edit and is never passed to the predictor.

In the transfer comparison, all breakfast boxes are excluded from neural training. Unedited normal breakfast-box validation images still set the product's cutoff. Both the shared and transfer fits use 1,400 optimization steps. Seeds 42 and 7 change initialization, minibatch sampling and flips. They use identical synthetic edits.

## Results across five products

Every mean includes missed images. Pairs show seeds 42 / 7. A hit means at least one predicted pixel overlapped the annotation. The outline reference uses the two-outline agreement rule from the previous experiment in isolation.

| Detector | Hits on 575 pasted objects | Mean Dice on pasted objects | Clean alarms out of 575 |
|---|---:|---:|---:|
| Previous outline agreement | 46 | 6.44% | 0 |
| Always return the strongest region | 361 / 332 | 39.97% / 41.01% | 575 / 575 |
| Normal validation maximum | 276 / 286 | 35.26% / 37.85% | 17 / 55 |
| Normal maximum with a zero floor | 260 / 278 | 34.10% / 37.37% | 11 / 8 |

Restoring the surroundings changed calibrated mean Dice to 35.17% / 37.83%. Whole-image smoothing therefore explains little of the improvement in this comparison. The simulated test still uses the same family of pasted shapes, lighting changes and shadows as training.

The normal validation maximum on pushpins was negative at both seeds. At seed 7 even a peak of −1 could trigger an alarm. After seeing 51 clean pushpin alarms, we also tested requiring a positive logit. This reduced the count to five. It is a retrospective control and costs some true detections.

### Real test photographs

| Decision | Structural hits out of 432 | Mean structural Dice | Mean logical Dice on 561 images |
|---|---:|---:|---:|
| Always return a region | 130 / 60 | 7.78% / 4.89% | 4.95% / 1.68% |
| Normal validation maximum | 46 / 34 | 5.30% / 4.08% | 0.40% / 0.06% |
| Normal maximum with a zero floor | 41 / 32 | 5.01% / 4.01% | 0.40% / 0.04% |

These scores describe the experimental model alone. When used only on images where the previous five-product detector returned an empty mask, neither calibrated variant recovered any additional annotated pixels at either seed. The full detector remains unchanged.

Breakfast-box image 006 illustrates why a hit can be misleading. At seed 42 the strongest region covered 11,440 of 14,560 annotated pixels but predicted 96,744 pixels in total. At seed 7 the proposal missed the defect entirely. Both proposals fell below the normal cutoff. On connector image 019 at seed 42 a more precise proposal reached 63.24% Dice but also fell below the cutoff. Changing the cutoff alone cannot fix both kinds of failure.

### Transfer to breakfast boxes

| Neural training products | Mean calibrated Dice on 102 pasted objects | Mean calibrated Dice on 90 real structural defects |
|---|---:|---:|
| All five | 5.78% / 14.92% | 0.00% / 0.00% |
| Other four | 8.53% / 16.59% | <0.01% / 0.00% |

The transferred model can locate some synthetic insertions. The real breakfast-box results provide no evidence for useful transfer. Training teaches a local visual change, while the actual cases include transparent layers, ordinary-looking material in the wrong place and surface damage resembling normal texture. The detector lacks a representation of which appearance is expected at each location. A useful next test would compare its response with the normal response at the same position before choosing a single region.

## Reproduce

Run from the repository root in the five-product environment. The product order controls the training schedule. The [collector](normal_parts/dense_paste_check.py) recalibrates on each target, checks masks through a PNG round trip and records the peak logit, annotated area, intersection and predicted area.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
mkdir "$out/shared" "$out/held"
for seed in 42 7; do
    python -m normal_parts.dense_paste_check "$seed" "${roots[@]}" > "$out/shared/$seed.json"
    python -m normal_parts.dense_paste_check "$seed" "${roots[@]}" --held breakfast_box > "$out/held/$seed.json"
done
python -m normal_parts.dense_paste_results "$out" | cmp - <(xz -dc normal_parts_dense_paste_results.json.xz)
python -m normal_parts.dense_paste_results
python -m unittest tests.test_dense_paste
```

Two independent shared fits at each seed reproduced the normal limits, real image records and original paste records exactly. Only the second run included the restored surroundings. The held-product fits ran once per seed. The [archive](normal_parts_dense_paste_results.json.xz) stores pixel counts and scores. The earlier full pipeline was replayed from counts. This experiment used benchmark feedback and does not establish blind generalization.
