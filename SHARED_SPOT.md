# Recognizing small marks on recurring items

The [shading study](SHARED_RELIEF.md) found that 17 missed defects in each run had no positive overlap even if we removed the alarm threshold. We asked two questions. Did shrinking each item hide the damage? Could comparing a mark with its surroundings help the network distinguish damage from ordinary shadows?

## Testing resolution first

The inspector finds recurring items and groups them by appearance. The breakfast box crops measured 138 pixels across. The shading network usually receives an 80-pixel version. We held the item locations and identities fixed and recalibrated each comparison on healthy examples.

| Shading network input | Additional physical hits | Additional healthy alarms |
|---|---:|---:|
| Original 138-pixel crop with existing weights | 0 / 0 | 0 / 0 |
| Shrunk to 80 and enlarged to 138 with existing weights | 0 / 0 | 1 / 0 |
| Original crop after training on random 80-pixel windows at original spacing | 0 / 0 | 2 / 0 |

Pairs show seeds 42 and 7. We used the previous position-relative response and kept existing warnings. Higher resolution alone failed to recover any of the missed photos. The separate scale experiment stays outside the inspector.

## Learning what makes a dark spot unusual

A stem and a puncture can both be darker than the surrounding fruit. We adapted the [earlier spot model](normal_parts/spot_context.py) to the shared inspector's discovered groups. This experiment uses the first 96 healthy training photos and 62 healthy validation photos. No product name or fixed fruit position enters the check.

1. Resample each original item crop directly to 128 pixels. Find up to six dark spots near the interior. Measure color and its variation in four rings around each spot.
2. Darken irregular areas on healthy training patches. Fit two small neural classifiers on these simulated marks and normal patches. One sees the actual color statistics. The other sees how much the color changes from the center relative to nearby variation.
3. For each classifier, subtract the highest score observed on healthy training and validation examples of the same item group. Add the two differences at the **same spot**. A high contrast score can be offset by an ordinary color score.
4. Only inspect photos without an existing warning. If the best combined score is positive, use the color difference between the center and surrounding surface to trace the mark.

The combined score, candidate selection and boundary rule are engineered. The two classifiers learn from examples. This remains a hybrid system.

## Results on 275 breakfast box photos

| Check | Physical hits out of 90 | Healthy alarms out of 102 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous | 62 / 53 | 1 / 3 | 51.782 / 45.341% | 87.898 / 87.287% |
| Color alone | 62 / 54 | 1 / 3 | 51.782 / 46.178% | 87.898 / 87.298% |
| Contrast alone | 66 / 58 | 5 / 5 | 54.370 / 48.223% | 87.851 / 87.269% |
| Both after reducing to 80 pixels first | 64 / 56 | 2 / 4 | 52.731 / 46.584% | 87.877 / 87.273% |
| **Both from original crops** | **65 / 57** | **1 / 3** | **53.568 / 47.421%** | **87.913 / 87.309%** |

Contrast alone scored higher on the average damaged photo. We retained the combination because it improved both structural measures over the prior inspector without adding healthy alarms. Direct access to the original detail helped this local comparison in both runs. Pooled combined Dice reached 88.617 / 87.356%. Logical predictions stayed unchanged.

Both runs recovered photos 034, 060 and 071 with individual Dice of 50.4%, 75.3% and 35.1%. The second also recovered 058 at 26.4%. For example, on 071 all 117 highlighted pixels were correct, yet the annotation covered 550 pixels. The single best spot can explain only part of a larger defect. Both runs still missed every damaged pixel on 25 / 33 photos.

The same benchmark informed development. Different training seeds measure sensitivity to training choices on these photos. Independent validation remains necessary.

## Reproduction

Run from the repository root with the five extracted collections.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_spot_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_spot_${seed}.txt" -
done
```

Substitute `normal_parts.shared_surface_scale` and omit the pipe to run the resolution controls separately. These commands refit the earlier inspector on eligible collections. The recorded spot runs used saved previous masks, verified the six prior fields and refit the item discovery and classifiers. An independent replay used saved candidate scores. The scale study used stored crop responses. Only breakfast boxes qualified, so the other four products retain their archived scores.

The [seed 42](shared_spot_42.txt) and [seed 7](shared_spot_7.txt) reports use the [connector report format](SHARED_CONTACT_PATH.md). The rows named raw, ratio and joint correspond to color, contrast and their combination.
