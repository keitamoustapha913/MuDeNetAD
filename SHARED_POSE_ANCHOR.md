# Where should a missing label have been?

On bottle 004 the inspector correctly warned that both labels were missing. But the warning extended into the black background. In run 42 it covered only 14,216 of the 30,162 annotated pixels. The two rectangles had about the right combined area. Moving them was more promising than making them larger.

The earlier [alignment](normal_parts/shared_variants.py) estimates the product's center from pixels that differ from the border. A missing bright part can change that estimate even when the camera stays still. We tested whether the rest of the product could locate the missing part.

## Learning a stable reference

1. Refit the [appearance groups](SHARED_VARIANTS.md) and [moving component detector](SHARED_PLACEMENTS.md) on the first 96 healthy training photos and the healthy validation split. Only bottles qualified on these five products. No product name or label coordinates enter the model.
2. Start from the earlier alignment at one quarter of evaluation resolution. In each training batch independently hide each discovered component with probability one half by filling its box with a random color.
3. Learn a small neural network that transforms each pixel's color into three features and a spatial template that matches those features. Compare the template at every circular translation using Fourier transforms. Training rewards the original alignment over every competing translation. Seeing different components covered encourages the model to rely on stable visual evidence.
4. For a control, correlate the original colors directly with the average healthy image. For each method measure the largest absolute displacement along either axis on the unedited healthy training and validation images. In both runs the resulting limits were three grid cells for the network and four for the average image.
5. Only reconsider a nonempty prediction if it exactly matches the earlier component placement warning. Move it when the measured displacement exceeds the method's healthy limit. Reject any move that clips pixels. A third option requires both methods to trigger and agree within one cell on each axis.

## Did the network learn to locate the product?

We randomly hid components on the 54 healthy validation bottles and moved each image by up to 12 grid cells per axis. The larger of the two absolute axis errors averaged **0.407 / 0.296 cells** for the network and **1.981 / 2.333** for the average image. Each pair shows seeds 42 and 7. These edits test recovery of known shifts relative to the original registration. They do not measure perfect physical alignment or transfer to a new camera.

## Results on real bottles

| Method | Logical Dice | Mean logical Dice per photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 86.892 / 86.293% | 84.708 / 84.766% | 86.868 / 86.321% |
| Average image | 88.065 / 87.346% | 85.684 / 85.606% | 87.890 / 87.241% |
| Neural anchor | 88.021 / 87.315% | 85.639 / 85.573% | 87.851 / 87.214% |
| Require agreement | 88.021 / 87.315% | 85.639 / 85.573% | 87.851 / 87.214% |

All three methods improved the same six logical photos. On bottle 004 the neural correction raised Dice from 45.82 / 47.01% to 89.90 / 87.38%. On 075 it reached only 62.82 / 62.12%. The original warning also included an intact lower label. Translation cannot fix a wrong component choice.

We use the neural anchor in the updated research comparison because it recovered simulated shifts more accurately in both runs. The simpler average image achieved slightly better real logical Dice. The real benchmark provides no evidence of a neural advantage here. Both findings matter because the test errors guided development.

The other 1,562 predictions per run stayed unchanged, including all physical and healthy photos. All 15 pooled targets remain satisfied. This is a narrow correction. It still relies on the earlier detector's choices about which components to flag and assumes the images differ mainly by translation.

## Reproduction

The [report](shared_pose_anchor.txt) evaluates the added stage against [frozen earlier predictions](SHARED_PALETTE_REFINE.md#reproduction). It refits the components and alignment models. The earlier inspector is not retrained in this replay. A second fit using separately cached annotation masks reproduced all 24 bottle rows and checked that every prediction kept its pixel count. For live images, attach the [review](normal_parts/shared_pose_anchor.py) with `Inspector.attach(base, images, valid, seed)` and call `predict(image)`.

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_pose_anchor_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_pose_anchor.txt -
```

Limit and challenge pairs list average image first and network second. Metric rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice. Change rows count logical improvements, logical regressions, physical improvements and physical regressions. Logical means include all defective logical photos.
