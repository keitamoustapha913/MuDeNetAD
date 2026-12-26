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

## Practicing local surface damage

We also simulated scuffs on bright material found in normal photos. A small network learned to locate the changed surface, including patches where the underlying texture was still visible. We tested replacing an existing prediction when a local peak exceeded the validation limit, and also using the new network only on photos with no previous warning.

| Structural Dice on 82 damaged bags and the good controls | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous inspector | 68.99% | 71.53% |
| Replace using local peaks (`3_0`) | 66.22% | 67.83% |
| Use only when no earlier warning | 68.86% | 71.53% |

In the first run, on damaged bag 020 the network covered 594 of 642 marked pixels with a 633-pixel warning. The earlier warning missed the patch entirely. But on bag 057 it replaced a warning that touched 3,512 marked pixels with one that touched none. Across all photos, direct replacement increased the number of complete misses by one in both runs. The fallback recovered no missed defects. We kept the earlier inspector.

Run `python -m normal_parts.surface_wear SEED ROOT OUTPUT` with seeds 42, 7 and 13. The archive groups the three candidate reports by seed. Run `python -m normal_parts.wear_results` for the two paired comparisons. There is no matching third integrated baseline in this study.

## Changing the finish of a whole component

Instead of adding a patch, we reduced the contrast of a connected bright object in its original surroundings. We estimated the brightness separating the two groups from good training images and calibrated the network on good validation images. In some photos a bright region may represent only part of an object or several touching objects.

| Pooled structural Dice using local peaks (`3_0`) | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous inspector | 68.99% | 71.53% |
| Replace with single network | 67.22% | 70.58% |
| Replace with median-area network prediction | 67.95% | 71.28% |
| Use median area only if previously silent | 68.99% | 71.70% |

The median chooses a whole prediction from networks started at 42, 7 and 13, including empty masks. Both columns use the same three candidate networks. The fallback added one detection at seed 7 and changed nothing at seed 42. The median proposal did not fire on faint object 067. We retained the existing inspector.

Run `python -m normal_parts.matte_component SEED ROOT OUTPUT` for the three seeds. The grouped archive is `normal_parts_bag_matte.json.xz`. Run `python -m normal_parts.matte_results` for the paired comparisons and lists of changed photos.

## Can a network infer which end lost a component?

When the earlier model could see a shaft but could not find its usual landmark, it sometimes highlighted both ends. We trained a network on pairs of end patches from good photos. We removed one landmark from the list of detected positions and used its known position as a training label. Each patch faces along the same shaft toward its opposite end. During training we covered varying amounts of the outer portion of both patches to encourage the network to use the shaft itself.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Correct direction on intact validation pairs | 119/119 | 119/119 |
| Correct with outer portions masked | 116/119 | 119/119 |
| Existing structural Dice | 68.99% | 71.53% |
| Replace two-end warning with predicted end | 68.64% | 71.72% |
| Previously detected defects lost | 2 | 1 |

The intact examples withheld the landmark coordinates from the body detector. The visible head could still give the answer away. On damaged bags, selecting a single end removed all overlap on bag 024 in both runs and bag 030 in the first. Only three of the 341 photos per run matched the relevant two-end warning. Even perfect direction on these three photos would leave most localization errors untouched. We kept both ends in the shared detector.

Run `python -m normal_parts.free_end_check SEED ROOT OUTPUT` with seeds 42 and 7. The two compressed reports are grouped by seed in `normal_parts_free_end.json.xz`. Run `python -m normal_parts.free_end_results` for the replay and alternative offsets. We used the original projection distance of one radius and chose direction by validation accuracy, breaking ties in favor of the visible network. The replay infers earlier warnings by equal overlap and area counts, which cannot establish mask identity.

## Does local contrast help behind transparent packaging?

We added two brightness detail channels using neighborhoods of 7 and 23 pixels. We recomputed them after inserting an object so they could not reveal the original pixels directly. Both models practiced on the same mixture of translucent artificial textures and 892 object crops mined from good bags. The control saw only color. We used the largest response on good validation photos at each smoothing scale as the alarm limit.

| Structural Dice using the 7-pixel smoothing scale | Start 42 | Start 7 |
|---|---:|---:|
| Existing color abundance pipeline | 70.47% | 73.61% |
| Color-only network when the pipeline is silent | 70.08% | 50.69% |
| Local contrast network when silent | 70.91% | 73.61% |
| Local contrast network replacing earlier warnings | 69.46% | 67.04% |

The color control highlighted 139,933 pixels on good bag 075 in the second run. Local contrast avoided that error. As a fallback it recovered damaged bag 077 at start 42, with 1,036 hits out of 1,197 marked pixels. The 95% resampling interval for the pooled change was 0 to +1.54 points. It changed nothing at start 7. Both missed the faint screw on damaged bag 067. We left the individual networks out of the inspector.

Run `python -m normal_parts.contrast_insert SEED ROOT OUTPUT` with 42 and 7, repeating with `--rgb-only` in another directory. The grouped archives are `normal_parts_bag_contrast.json.xz` and `normal_parts_bag_rgb.json.xz`. Run `python -m normal_parts.contrast_results` to check the paired results across all 341 photos per fit.

## Do two networks agree on the right pixels?

We trained two pairs of networks and kept pixels highlighted by both members. We used the common pixels when available and kept the earlier prediction otherwise. The table uses the smallest smoothing scale. Both pairs were compared with both complete inventory fits on the same photographs.

| Texture training starts | Structural Dice with inventory start 42 | Structural Dice with inventory start 7 |
|---|---:|---:|
| Previous inspector | 70.47% | 73.61% |
| 42 and 7 | 72.21% | 73.56% |
| 13 and 31 | 69.20% | 72.44% |

The first pair recovered damaged bag 077 for inventory start 42. Both networks also agreed on a region outside the marked defect on logical bag 019, losing all overlap in both inventory fits. Requiring at least 50% intersection over union between the two proposals still lost 019. Every tested smoothing scale reduced structural Dice in both comparisons with the second pair. Agreement alone is insufficient to override an existing warning. We kept the previous inspector.

Run `python -m normal_parts.contrast_pair 42 7 ROOT normal_parts_contrast_pair_42.json.xz` and repeat with 13 and 31 and output suffix 13. Run `python -m normal_parts.contrast_pair_results` for all comparisons, including a check that intersection plus union reproduces the summed single-model counts where the first pair reported overlap.
