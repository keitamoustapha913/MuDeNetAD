# Which side of a warning does a pixel resemble?

The [square crop experiment](COMPLETION_AUTOMATIC.md) expanded too many real connector warnings. Many missed pixels were close to the existing boundary, and the original mask could already contain extra pixels. This experiment uses the original inspection grid and learns to both add and remove boundary pixels.

## Learning on normal crops

One [neural classifier](boundary_affinity.py) receives six random 64 by 64 crops from each of 48 healthy training photos per collection. The five collections contribute 1,440 crops per fit. We paint ellipses with a color or brightness change and supply a shifted, expanded, eroded or intact prompt. A quarter of examples on average keep the original photograph and teach the network to leave the prompt unchanged.

Inside a three-pixel band we compare each pixel with the average colors inside and outside the supplied mask. Gaussian weights at three scales keep those comparisons local. The inputs include whether the pixel is currently marked and the fraction marked at each scale. The model receives no product names, absolute positions or real defect labels. A proposed correction cannot create an alarm or clear a whole warning. It can still remove all correct pixels while leaving a misplaced warning.

## Automatic inspection

We evaluated the same fitted network on 312 connector photos and 310 pushpin photos per run. Both use the [integrated inspector](PAIRED_LIVE.md) at seed 42. Each pair below gives boundary model seeds 42 and 7, with different crop draws and initial weights. These are two boundary fits on fixed predictions. The [archive reader](completion_check.py) checks all prior counts. The [scorer](boundary_affinity_check.py) reports both pooled and mean Dice, overlap counts and individual wins and losses.

| Product and edit | Pooled logical | Pooled physical | Mean physical | Pooled combined |
|---|---:|---:|---:|---:|
| Connectors, prior | 95.83 | 89.38 | 73.41 | 95.48 |
| Connectors, trim at 0.5 | 96.17 / 96.20 | 90.07 / 90.17 | 73.74 / 73.80 | 95.84 / 95.88 |
| Connectors, both at 0.95 | 95.86 / 95.92 | 89.55 / 89.57 | 72.81 / 73.07 | 95.52 / 95.58 |
| Pushpins, prior | 94.29 | 85.16 | 80.65 | 94.15 |
| Pushpins, trim at 0.5 | 94.56 / 94.56 | 83.43 / 82.23 | 78.81 / 77.68 | 94.39 / 94.37 |
| Pushpins, both at 0.95 | 94.44 / 94.45 | 85.25 / 85.30 | 80.75 / 80.69 | 94.30 / 94.30 |

The [full results](boundary_affinity_results.txt) include addition alone and two other bidirectional thresholds. Trimming at 0.5 preserved overlap on all 81 previously located connector defects and all 108 logical cases at both seeds. It improved 49 and 48 physical masks and worsened 24 and 28. On pushpins the same rule missed the 85% pooled physical target in both fits. A pooled combined gain by itself would hide that regression. We retained the original integrated inspector.

## Do image features help?

The [controls](boundary_trim.py) erode the prediction by one pixel or refit the network after zeroing all image features in both training and inspection. The shape-only network sees mask membership and three local coverage estimates. The [control results](boundary_trim_results.txt) reproduced all original and visual trim summaries. Connector mean physical Dice fell to 70.09 with erosion and 73.32 / 73.29 with the shape-only model. On pushpins erosion fell to 74.06 while the shape-only model stayed near 80.65. The photographic information helps on connectors but can also lead to harmful edits.

## One conservative decision for both collections

After inspecting those results we compared [three stricter removal thresholds](boundary_removal_results.txt). A cutoff of 0.95 removes only marked pixels whose predicted probability of belonging to the warning is below 0.05. It never adds pixels. This was the only tested removal setting that increased all three pooled metrics and all three per-photo means across both products at both boundary seeds. It was selected retrospectively. The improvements are small, particularly on individual pushpin defects.

| Product | Pooled logical | Pooled physical | Mean physical | Pooled combined |
|---|---:|---:|---:|---:|
| Connectors | 95.86 / 95.92 | 89.42 / 89.49 | 73.46 / 73.53 | 95.51 / 95.57 |
| Pushpins | 94.43 / 94.43 | 85.19 / 85.23 | 80.66 / 80.66 | 94.28 / 94.29 |

All prior overlaps survived at this cutoff. At seed 7 five physical pushpin outlines improved and ten worsened. More testing is needed before adoption. The measurements do not establish an improvement on the other collections or with different starting masks.

## Reproduction

Use the [normal directories and their order](LIVE_INVENTORY.md) with the [paired checkpoints](PAIRED_LIVE.md). Create each missing prediction archive once. Each result starts with the boundary seed, product, inspector seed and number of photos changed by any option. Each method records pooled Dice, mean Dice and overlap count for each group, followed by declines and gains.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for i in 4 3; do
  archive=.artifacts/five/completion-42-$i.xz
  if [ ! -f "$archive" ]; then
    python -B -m completion_masks .artifacts/five/live-both-42 42 "$i" "$archive" "${roots[@]}"
  fi
done
archives=(.artifacts/five/completion-42-{4,3}.xz)
for seed in 42 7; do
  python -B -m boundary_affinity_check "$seed" "${roots[@]}" --archives "${archives[@]}"
done | cmp - boundary_affinity_results.txt
for seed in 42 7; do
  python -B -m boundary_trim "$seed" "${roots[@]}" --archives "${archives[@]}"
done | cmp - boundary_trim_results.txt
for seed in 42 7; do
  python -B -m boundary_affinity_check --removal "$seed" "${roots[@]}" --archives "${archives[@]}"
done | cmp - boundary_removal_results.txt
python -B -m unittest tests.test_boundary_affinity tests.test_completion_net tests.test_completion_compare tests.test_completion_distance tests.test_completion_reference
```

## Additional automatic inspections

The [follow-up](boundary_followup_results.txt) uses the same five-product boundary training and the previously selected 0.95 removal cutoff. We verified all 330 bottle predictions from inspector seed 42 and all 312 connector predictions from inspector seed 7. The table shows percentages before and after the edit.

| Collection | Inspector seed | Boundary seed | Logical pooled | Physical pooled | Physical mean | Combined pooled |
|---|---:|---:|---:|---:|---:|---:|
| Bottles | 42 | 42 | 88.502 → 88.591 | 86.902 → 86.960 | 77.961 → 77.957 | 88.295 → 88.380 |
| Bottles | 42 | 7 | 88.502 → 88.663 | 86.902 → 87.060 | 77.961 → 78.039 | 88.295 → 88.456 |
| Connectors | 7 | 7 | 95.938 → 96.022 | 89.254 → 89.362 | 73.154 → 73.271 | 95.584 → 95.670 |
| Pushpins | 7 | 7 | 94.360 → 94.504 | 85.364 → 85.431 | 80.887 → 80.896 | 94.220 → 94.363 |

The second pushpin inspection checked all 310 photographs. The conservative removal improved 57 logical and five physical outlines while worsening two logical and ten physical outlines. The small mean physical gain therefore coexists with more losses than wins. This fit uses normal crops from all five products, unlike the [three-source calibration experiment](BOUNDARY_CALIBRATION.md).

The connector gain survived a change in the initial inspector. There were 69 improved logical outlines and two declines, with 36 improvements and ten declines on physical cases. Every previously overlapping case retained overlap. Bottles improved in pooled scores, but their mean physical score moved in opposite directions between boundary fits. This is a retrospective comparison on the same development collections. The [training transfer experiment](BOUNDARY_TRANSFER.md) also demonstrates that new crop draws can reverse a gain.

Create any missing archives with the same command as above using the indicated inspector seed and root index. Run the following in the same shell.

```bash
{
  for seed in 42 7; do
    python -B -m boundary_affinity_check --removal "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-0.xz
  done
  python -B -m boundary_affinity_check --removal 7 "${roots[@]}" --archives .artifacts/five/completion-7-{4,3}.xz
} | cmp - boundary_followup_results.txt
```
