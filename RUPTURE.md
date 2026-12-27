# Finding a break in a smooth surface

The source breakfast-box photos already measure 640 by 512 pixels. The loader preserved that resolution. Looking at missed defects showed dents and cuts with a light edge next to a dark one. The earlier synthetic marks often changed brightness in just one direction.

## Experiment

We reused the [smooth material discovery](BLEMISH.md) step, which selected breakfast boxes among the five earlier collections. The model samples 12 crops per normal training photo from the smoothest recurring material region. A convolutional network learns to outline simulated changes using colour and local contrast at two scales.

Half the simulated changes use a light side and a shadow side along an irregular contour. The control applies one brightness shift across the same contour. Both versions also practice on translucent patches and displaced texture. Training uses 351 normal photos and 1,100 batches per network. Run A averages starts 42 and 7. Run B averages 13 and 31. Each network sees four rotations at prediction time.

## Why normal tray edges matter

Even on good photos, some edges repeatedly produced high scores. For each location we average the scores of 62 good validation images, then smooth that map over a 15-pixel square. We subtract the amount by which the local average exceeds −2. This only reduces scores. Each connected patch of positive scores receives the sum of its scores. We keep the strongest patch if it exceeds the largest patch score on the same good validation images. An existing warning always takes priority.

The calibration map and the alarm limit use the same validation photos. A location that regularly triggers the model may also contain real damage. This correction can suppress it. The simulated damage, calibration choices and selection of the smoothest material were influenced by benchmark failures. Independent testing remains necessary.

## Results on 90 damaged boxes

| Training and scoring | Mean structural Dice A / B | Complete misses A / B |
|---|---:|---:|
| Previous detector | 42.59% / 39.80% | 37 / 39 |
| Uniform shift, raw | 43.17% / 40.49% | 36 / 38 |
| Uniform shift, calibrated | 42.59% / 40.68% | 37 / 38 |
| Light and shadow, raw | 43.17% / 40.48% | 36 / 38 |
| Light and shadow, calibrated | 43.49% / 40.70% | 36 / 38 |

The calibrated light-and-shadow check changed only photo 053 in each run. Its prediction covered 2,546 and 2,593 of 3,070 marked pixels, with 3,244 and 3,328 predicted pixels. The two outlines scored about 81% Dice. Without calibration, run A flagged a different damaged box and run B predicted more than twice the marked area on 053. Uniform shifts with calibration recovered 053 only in run B. One example is too little evidence to establish a general advantage.

The five-product audit reused earlier counts for the other four products. No good-photo alarms or logical predictions changed. Both runs still cleared all 15 pooled targets.

## Reproduce

From the repository root with the vision environment active, run the following commands. The first loop retrains eight networks. The final two commands replay the saved counts without training.

```bash
for run in 42 7; do
    for kind in flat paired; do
        python -m normal_parts.rupture_check .artifacts/cross/breakfast_box /tmp/rupture "$run" "$kind"
    done
done
python -m normal_parts.rupture_results /tmp/rupture
python -m normal_parts.rupture_results
python -m normal_parts.five_product_audit
```
