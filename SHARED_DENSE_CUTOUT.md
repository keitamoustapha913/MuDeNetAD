# Can the network draw around the damage inside a part?

The [damage classifier](SHARED_DENSE_CORRUPTION.md) highlights a rectangle. Its training exercise leaves an extra clue. When we cut an artificial hole in a healthy part, we know exactly which pixels were replaced. We can train a second network to draw the hole.

The [segmentation experiment](normal_parts/shared_dense_cutout.py) uses the same healthy crop collection and corruption process. In each batch of 40 examples, eight are left untouched. A convolutional network predicts a score at each pixel. Positive pixels receive three times the weight of background pixels in the training loss. At inspection time we average the scores across four rotations and project the result onto the candidate rectangle.

We only trim rectangles introduced by the guarded average classifier. Earlier recount and stain corrections stay fixed. If a trim removes everything we keep the rectangle. This step cannot recover a missed part or move a warning to a different object.

## Comparison

We evaluated the same 341 bags in [run 42](shared_dense_cutout_42.txt) and [run 7](shared_dense_cutout_7.txt). The other four products failed the mobile count check as before. The two thresholds are experimental choices. A positive score keeps the central prediction. A lower cutoff of −2 allows more surrounding pixels.

| Outline | Mean structural Dice per damaged photo | Pooled structural Dice | Pooled combined Dice |
|---|---:|---:|---:|
| Rectangle | 25.020 / 22.716% | 37.710 / 27.093% | 79.390 / 78.690% |
| Positive scores | 27.113 / 24.289% | 39.240 / 27.412% | 79.475 / 78.756% |
| Scores above −2 | 26.810 / 24.059% | 39.275 / 27.526% | 79.462 / 78.745% |

All three methods found part of 35 / 32 of 82 physical defects and 51 / 50 of 137 logical defects. Healthy alarms stayed at zero / two of 122 and pooled logical Dice stayed at 80.192 / 80.043%. The positive cutoff did better when each damaged photo had equal weight, while the lower cutoff slightly improved pooled structural Dice.

The isolated positive-score patches improved in nine of 11 and seven of ten cases. Two worsened per run. One patch in the second run missed the damaged part before and after trimming. The individual patch comparison excludes any separate regional coverage warning, which the full evaluation retains. For example, on 071 the patch Dice rose from 24.59% to 63.51 / 55.34%. On 039 it fell from 65.76% to 40.24 / 42.54%.

This is a small retrospective improvement on a separate experimental detector. It still misses most damaged bags. Even perfect trimming on detected items would leave those misses unresolved.

## Reproduce

Run each seed from the repository root. The command refits the earlier models and reports their scores before evaluating both outline thresholds.

```bash
for seed in 42 7
do
  python -m normal_parts.shared_dense_cutout "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
python -m unittest tests.test_shared_dense_cutout
```
