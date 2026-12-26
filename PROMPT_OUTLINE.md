# Learning to redraw a rough warning

In the two [shared inventory runs](COLOR_ABUNDANCE.md), damaged bag 068 had 4,985 marked pixels. Each run found 1,562. On bag 072 both covered 957 of 984 marked pixels, but their warnings extended over 3,870 pixels or more. Both are examples where finding the right object and drawing its boundary are separate problems.

We use a brightness threshold estimated from normal photos to collect connected regions. We vary the brightness, orientation and scale of each region, then distort its outline with a smooth random field. The network receives the color image and this rough outline. Its task is to recover the original region. The training mask is an estimate based on brightness. It can include multiple touching parts or omit dark material.

At inspection time we center the crop on the earlier warning and scale it by the square root of the highlighted area. We average predictions over four orientations. We skip empty, widely separated and very large warnings. This network can refine existing predictions but cannot find an entirely missed defect. The training and inference procedures use no product coordinates. The current experiment is restricted to the mobile inventory route.

## Reproduction

Use an existing output directory and set ROOT to the screw-bag data. The two full inspector fits save packed masks in sorted image path order. Evaluation verifies each against the original area and overlap counts before measuring the new outlines.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 42 7; do
    python -m normal_parts.warning_cache "$ROOT" "$s" "$OUT/$s.bin.xz"
done
for s in 42 7 13 31; do
    python -m normal_parts.prompt_outline "$ROOT" "$s" "$OUT/$s.pt"
done
python -m normal_parts.prompt_check "$ROOT" "$OUT" normal_parts_prompt_outline.json.xz
python -m normal_parts.prompt_results
python -m unittest tests.test_prompt_outline
```

The replay screens expansion, trimming, either change and a stricter overlap requirement at three probability cutoffs. The first three require at least half the smaller area in common. The stricter option requires intersection over union of at least one half. These comparisons use the same test images that motivated the experiment.

## Does the network use both inputs?

We learned from 1,926 regions in 360 good training photos. We applied the same automatic region extraction to 60 good validation photos, then distorted the outlines of the 280 resulting regions. The average starting Dice against the automatically extracted shapes was 58.73%. At a probability cutoff of 0.5 the network restored the following mean overlap.

| Start | Both inputs | Replace image with gray | Remove rough outline |
|---|---:|---:|---:|
| 42 | 89.67% | 45.60% | 59.55% |
| 7 | 88.69% | 39.90% | 57.64% |
| 13 | 90.22% | 41.17% | 59.20% |
| 31 | 90.32% | 46.69% | 60.21% |

Run `python -m normal_parts.prompt_validation "$ROOT" "$OUT"`. This checks the training exercise. The clean examples do not test how well a detector can locate real damage.

## Where the exercise failed to transfer

The two complete mobile refits reproduced the previous area and overlap counts for all 682 evaluations. We ran four separately trained outline networks on those masks. At cutoff 0.5, replacing warnings when at least half the smaller area overlapped reduced structural Dice from 70.47% to 62.49% and from 73.61% to 62.69% for matching starts. On damaged bag 078 the first fit increased a warning from 8,006 pixels to 18,450 while gaining only 148 correct pixels. A rough outline can describe a small surface defect or an empty space. Redrawing a whole object in those situations can erase useful evidence.

## Keep existing pixels and restrict additions

We tested extensions connected to the existing warning. The fine color check uses a 3-pixel averaging window on [relative color abundance](COLOR_ABUNDANCE.md). We then allow the network to add pixels supported by the 7-pixel window and connected to the expanded warning. This addresses an error like bag 057 where only the most strongly colored part was marked.

| Pooled structural Dice | Start 42 | Start 7 |
|---|---:|---:|
| Earlier inspector | 70.47% | 73.61% |
| Fine color only | 70.93% | 74.34% |
| Fine color and neural extension at 0.5 | 71.22% | 74.53% |
| Fine color and neural extension at 0.75 | 71.13% | 74.44% |

We selected the more conservative 0.75 cutoff after comparing results. Across four outline starts this variant reached 71.03–71.14% with inventory 42 and 74.44–74.54% with inventory 7. The extra gain over fine color alone is uncertain. Its paired 95% resampling intervals for matching starts were −0.08 to +0.63 and −0.03 to +0.24 percentage points. The stage can only extend existing predictions. We observed no reduction in complete misses. These retrospective comparisons include all good controls.

```sh
python -m normal_parts.prompt_color "$ROOT" "$OUT" normal_parts_prompt_color.json.xz
python -m normal_parts.prompt_color "$ROOT" "$OUT" normal_parts_prompt_extension.json.xz --combined
python -m normal_parts.prompt_color_results
python -m normal_parts.prompt_extension_results
```

## Could stable brightness boundaries replace the network?

As a separate check we measured how much of a connected bright region survives the next brightness threshold. The eleven thresholds span half to one and a half times the level estimated from normal photos. We ranked each region by the product of its retained fraction and Dice overlap with the original warning. We required over 90% retention.

With a minimum warning overlap of 40%, replacing the warning reduced structural Dice to 64.98% and 69.11%. Stable regions can merge several objects. A minimum overlap of 80% gave 70.54% and 74.08%, changing only one and three photos respectively. Neither recovered any completely missed defect. This experiment used the earlier color abundance masks and is excluded from the detector.

Run `python -m normal_parts.stable_regions_check "$ROOT" "$OUT" normal_parts_stable_regions.json.xz` followed by `python -m normal_parts.stable_regions_results` to compare replacement, expansion and trimming, including a second ranking with squared retention.

## Full pipeline verification

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --extended` at starts 42 and 7. Both reruns reproduced the selected route and all three counts on all 682 evaluations. The grouped report is `normal_parts_extension_live.json.xz`. Run `python -m normal_parts.extension_progress` to check the reports alongside the previously verified fits for the other four products.

Mean Dice per damaged bag reached 57.63% and 63.09%. No logical defect predictions changed. The warning on good bag 081 grew, so pooled logical Dice decreased by less than 0.001 percentage points in each run. Counts of good bags flagged stayed at five and six.
