# Detecting material inside a normally open center

The previous inspector missed an obstruction in photo 071 and marked part of the surrounding rim on 074. A separate warning on 040 covered only part of an extra object.

We found four recurring centers in healthy images by gradient voting and estimated the inner and outer extents from their brightness profiles. A neural classifier learned from artificial obstructions made by copying strips of rim material into the center. It uses brightness and variation across radii and angles. We required its logit to exceed the highest healthy training or validation score by log(99). This margin is a manual choice. The logit is not a calibrated probability.

If a warning already exists, we require it to cover at least 80% of the opening before replacing it with the center. We also check the next strongest candidate beyond the expected inventory. We expand an existing partial warning to its full extent only if it covers the center and mostly lies inside the candidate. Otherwise a hollow object such as the one in photo 072 can be marked as solid.

| Screw bag method | Structural Dice | Healthy alarms |
|---|---:|---:|
| Previous | 84.569 / 84.147% | 1 / 3 |
| Neural center without margin | 84.199 / 83.697% | 5 / 7 |
| Neural center with margin | 84.820 / 84.316% | 1 / 3 |
| With extra part, no center requirement for expansion | 84.837 / 84.331% | 1 / 3 |
| With extra part and center requirement | 85.016 / 84.508% | 1 / 3 |
| Substitute normal center brightness standard deviation for the classifier | 85.016 / 84.508% | 1 / 3 |

Seeds 42 and 7 use the same test images. The simple control gave the same final counts, so the experiment shows no advantage for the neural classifier. The selected method recovered all 364 annotated pixels on 071, marking 540. On 074 it reduced the prediction from 1,152 / 832 to 540 pixels, retaining 433 correct pixels. On 040 it found 1,777 / 1,789 of 2,201 pixels, up from 1,082 / 1,107.

Mean Dice per damaged bag rose to 77.14 / 76.15%. Three of 82 damaged images still had no overlap in each run. Logical results stayed unchanged. We used feedback from benchmark failures and the selection rules are hand-designed. The other four products use the previous archived counts.

## Reproduction

Set BAG to the extracted screw bag root. The check compares all proposed counts and the live runner checks only the selected masks by area and overlap.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_opening_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_opening_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_opening_report
python -B -m unittest tests.test_shared_opening
```
