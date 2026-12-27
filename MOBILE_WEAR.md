# Learning when dim material is still present

Two dark patches on screw threads exposed different errors. In photo 049 the detector missed the patch in one training run. In 045 it treated a dim screw as a short one and highlighted the possible missing ends of both screws. The two mistakes require different evidence.

## What the model learns

The existing paired component model aligns both objects and predicts their lengths. We sort the aligned views by length and threshold their median appearance to estimate the normal foreground for each position in the pair.

* **Surface damage.** We dim random sections of that foreground in normal training images. A small convolutional network sees brightness, local texture and expected foreground. Over 500 batches of 16 views it learns to predict the dimmed pixels. When the measured lengths agree with the usual pair, we sum predictions across the object's width. A peak must exceed all comparable normal validation peaks. We follow the connected interval above a tenth of that peak and project the estimated width back onto the image.
* **An apparently missing end.** When both parts look short, we check the area where the longer part normally continues. From normal pairs we estimate the typical colour difference between material and background after removing brightness. If the strongest match exceeds the 95th percentile of short-part background scores, we project only that part's dim extension. An existing warning larger than twice the new projection is preserved.

The network alone did poorly on the ambiguous pair. Sorting by apparent length put the damaged part in the wrong position. The colour comparison can check either candidate independently. The final projection uses a margin equal to the existing length tolerance in aligned grid cells. This margin and the decision rules are manual choices.

## Measured effects

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous result | 85.51% | 84.72% |
| Surface check alone | 85.61% | 84.94% |
| Extension check alone | 85.85% | 85.05% |
| Direct network mask in length order | 85.25% | 84.57% |
| Both checks without margin | 85.85% | 85.16% |
| Half margin | 85.94% | 85.26% |
| Full margin | **85.95%** | **85.27%** |

Only photos 045 and 049 changed in each run. Mean structural Dice per damaged bag rose from 73.67% and 72.97% to 74.31% and 74.27%. Both runs now completely miss seven of 82 damaged bags. No logical cases or normal photos changed.

The evaluation used 360 normal training and 60 normal validation images. With two independently fitted upstream models per seed, repeated training produced identical aligned inputs, neural response arrays and candidate count archives. The audit replays all 341 bag photos and retains archived predictions for the other four products. The test set informed development and the gains depend on two photos. These results need independent evaluation.

## Reproduce

Run from the repository root in the vision environment. The audit includes false positives on normal images in pooled scores. Each defective image contributes equally to the per-photo mean.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.five_product_audit
python -m normal_parts.mobile_wear_results
for seed in 42 7; do
    python -m normal_parts.mobile_wear_check .artifacts/cross/screw_bag /tmp/wear "$seed"
done
python -m normal_parts.mobile_wear_results /tmp/wear
python -m unittest tests.test_mobile_wear tests.test_five_product_audit
```
