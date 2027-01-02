# Finding an unusually dark mark inside a recurring item

Both runs found the same previously missed physical defect on breakfast box 061. The other 274 box predictions stayed identical in each run. A brightness measurement raised the alarm. The network helped decide how much of the mark to highlight.

## What the inspector learned from healthy photos

Imagine stacking photos of similar fruit so that their darkest spots line up. If the spots usually appear in the same part of each fruit, the stack can reveal what a healthy spot looks like.

The inspector groups items using the earlier portion detector. Within each 80 × 80 crop it finds the darkest 7 × 7 average within 30 pixels of the middle. It requires at least 16 training crops and a healthy validation example. It skips groups where the median distance from the typical spot position exceeds 10 pixels.

One group of 192 crops qualified. The typical position was row 45, column 37 and the median distance was 6.4 pixels. The other group had a median distance of 18 pixels. The inspector aligned 21 × 21 patches from the 97 closest examples, including ties. Otsu thresholding of their median image gave a 90-pixel dark region. Empty regions and shapes touching the patch edge are rejected.

A small convolutional network practiced outlining artificial dark marks of different shapes and strengths. Each batch contained 18 edited and six unedited examples. The usual dark region set the scale of the edits. Training used 350 updates.

The inspector only checks photos where earlier stages found nothing. On 061, the darkest local average was 38.69, below the healthy training and validation minimum of 45.82. The final outline keeps pixels inside the usual dark region where the network score exceeds −1 before conversion to a probability.

## Which part helped?

Photo 061 contains 216 annotated damaged pixels. Each pair gives seeds 42 and 7.

| Method | Predicted pixels | Correct pixels | Dice on 061 |
|---|---:|---:|---:|
| Previous inspector | 0 / 0 | 0 / 0 | 0 / 0% |
| Network peak above healthy maximum | 0 / 0 | 0 / 0 | 0 / 0% |
| Individual pixels below brightness limit | 137 / 137 | 137 / 137 | 77.62 / 77.62% |
| Usual shape alone | 267 / 267 | 181 / 181 | 74.95 / 74.95% |
| Network outline after brightness alarm | 238 / 184 | 169 / 152 | 74.45 / 76.00% |
| Network outline inside usual shape | 160 / 161 | 157 / 150 | **83.51 / 79.58%** |

The network peak alone also added a healthy alarm in the first run. The final method kept healthy alarms at 1 / 3 of 102. Mean structural Dice across 90 damaged boxes rose from 61.529 / 58.307% to 62.457 / 59.191%. Pooled structural Dice rose from 88.515 / 88.062% to 88.521 / 88.068%. Logical predictions stayed unchanged.

This is one example seen twice. We examined benchmark failures and compared score cutoffs on this example. The trigger, search window and combination rule are hand-designed. The result gives little evidence about unfamiliar products or defects. A new blind evaluation is needed.

## Reproduction

The [first report](shared_inner_landmark_42.txt) and [second report](shared_inner_landmark_7.txt) give seed, product, method, pooled logical Dice, logical photos reached, pooled structural Dice, damaged photos reached, pooled combined Dice and healthy alarms. Box rows also give mean structural Dice, damaged photos with a misplaced nonempty prediction and mean logical Dice. A single correct pixel counts as reaching a photo.

We refit the new check from healthy photos with saved prior predictions. A separate replay using saved crops reproduced all 550 final box masks and all box rows. Only breakfast boxes qualified after checking healthy data for all five products. The other four scores come from the [previous study](SHARED_CENTER_HEATMAP.md). To rebuild the eligible prior predictions without the cache, run from the project root.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_inner_landmark_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_inner_landmark_${seed}.txt" -
done
```
