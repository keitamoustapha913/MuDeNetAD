# Transferring texture training to screw bags

The pin experiments improved the outlines of foreign objects. We tested the same synthetic texture and narrow-insert objectives on good screw-bag photographs. We also tried lowering the contrast of real parts isolated from normal photos. The latter experiment extracted 892 examples from the normal training images, rotated and rescaled them, then blended them into random crops. The goal was to imitate objects partly hidden by transparent packaging.

The main weakness was replacing earlier warnings indiscriminately. At the middle smoothing scale, direct replacement with the texture network reduced pooled structural Dice from 68.99% and 71.53% to 61.26% and 68.25%. The narrow-insert network gave 66.74% and 67.87%. The faint-copy network gave 68.21% and 70.32%.

## Can the networks help when the detector finds nothing?

We kept existing predictions and checked whether at least two of the three networks raised an alarm on an otherwise empty photograph. At the smallest smoothing scale we used the first available mask in the order faint copy, texture and narrow insert.

| Screen | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous pooled structural Dice | 68.99% | 71.53% |
| With two votes | 69.50% | 71.96% |
| Mean structural Dice per damaged photo before | 55.01% | 58.51% |
| Mean with two votes | 56.77% | 60.45% |
| Missed damage before | 21 of 82 | 18 of 82 |
| Missed damage with two votes | 19 of 82 | 16 of 82 |
| Good bags flagged before and after | 5 | 6 |

The gain came from only two photographs per run. The same defect was recovered in both runs on one of them. The 95% resampling intervals for the pooled gains both reach zero. The votes are at photograph level. These saved counts cannot establish whether the networks highlighted the same pixels.

A separate experiment estimated the frequency of local colors at each brightness level. Where all three spatial scales proposed larger areas than an existing warning, we tried the middle scale. Combined with voting this reached 69.73% and 72.41% pooled Dice, but the per-photo means fell slightly compared with voting alone. The verified five-product table retains the previous bag results pending stronger evidence.

## Reproduction

Use the screw-bag dataset as ROOT. Use separate existing output directories and repeat the seeded commands for seed 7.

```sh
python -m normal_parts.textured_insert 42 ROOT TEXTURE_DIR
python -m normal_parts.slender_insert 42 ROOT NARROW_DIR
python -m normal_parts.faint_copy 42 ROOT FAINT_DIR
python -m normal_parts.local_tint ROOT tint.json.xz
python -m normal_parts.bag_transfer
```

The last command reads the committed per-image counts for all 341 bag photographs per run. The seeded archives group both reports under seed keys. This is an exploratory comparison using the same benchmark that guided development.
