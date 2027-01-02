# Is a part missing, or is its end broken?

Two missed logical defects accounted for 280,689 missed pixels in both [experimental texture runs](SHARED_DENSE_TEXTURE.md). Bags 067 and 075 each contained one screw where two were expected. The endpoint network gave the second candidate a low score, but a check on the total amount of visible material rejected the warning. Bright areas elsewhere can contribute to that total.

## Looking for a second part

The [new check](normal_parts/shared_dense_residual.py) asks what remains after accounting for the visible parts.

1. Refit the compact component detector and the long-part networks. The latter learn from healthy images with two distinct, recurring lengths.
2. On the first 96 healthy training photos, sample texture along the two strongest proposed parts. Keep repeating patterns aligned with each part's direction. In both runs the median frequency fell between seven and eight repeats per 32-pixel window.
3. Exclude the strongest long part, the compact components and the edge of the search area. Look for any remaining patch with the learned spacing and sufficient contrast.
4. Only issue a new shortage warning if no such patch remains and the second endpoint scores below every healthy training and validation example. Leave previous nonempty predictions intact.

An absent part has no visible outline. The existing [free space check](normal_parts/shared_free_space.py) marks the unoccupied interior of the bag. This explains why one missed shortage can affect more pixels than many surface defects. The same choice can produce an enormous false warning when a damaged part is mistaken for a missing one.

## What about an extra part?

The earlier inspector skipped the extra-part check if a previous detector had already highlighted anything. In one run a misplaced warning on bag 042 hid an extra screw. In the other run a similar error occurred on 059.

We now let a third endpoint override that earlier warning when it scores above the healthy range, all three parts have positive alignment scores and the proposals are physically distinct. If half or more of the smaller proposed outline overlaps the larger, we reject the replacement. This prevents a second view of a single part from being counted as another object. We highlight the parts belonging to the overrepresented length group.

## Results

The [report](shared_dense_residual.txt) compares the same 341 bags in both runs. Pairs show seeds 42 and 7. A hit means at least one correct pixel.

| Check | Logical hits / 137 | Pooled logical Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 130 / 117 | 93.186 / 92.856% | 69.995 / 64.138% |
| Weak endpoint alone | 132 / 119 | 95.222 / 94.899% | 29.688 / 28.784% |
| No remaining texture alone | 132 / 119 | 95.222 / 94.899% | 47.976 / 34.758% |
| Both shortage signals | 132 / 119 | 95.222 / 94.899% | 69.995 / 64.138% |
| Both plus unrestricted third part | 133 / 120 | 95.294 / 94.956% | 68.273 / 62.632% |
| Both plus distinct third part | 133 / 120 | 95.294 / 94.956% | 69.995 / 64.138% |

Each shortage signal alone caused broad warnings on damaged bags. Together they changed only the two missed shortages. Allowing a third part without checking overlap erased a correct physical warning on bag 076 in both runs. Requiring distinct outlines kept that warning.

Mean logical Dice per photo rose from 77.349 / 70.236% to 79.326 / 72.118%. Combined pooled Dice reached 94.798 / 94.316%. Healthy alarms stayed at 1 / 2 of 122. The inspector still missed 4 / 17 logical defects and 24 / 27 physical defects.

The endpoint networks and frequency estimate use healthy examples. The exclusion widths, overlap rule, texture strength cutoff and decision to combine the signals are engineered. Test errors informed development. The method assumes visible repeated texture and can miss real shortages when unrelated objects have similar markings. This experiment runs on the screw bags selected by the inventory route. The main five-product results are unchanged.

## Reproduce

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
  -m normal_parts.shared_dense_residual_report .artifacts/cross/screw_bag \
  42 shared_dense_texture_42.txt.xz 7 shared_dense_texture_7.txt.xz
```

To save the final distinct-part predictions, insert `--save-to /tmp` after the product directory. The [seed 42](shared_dense_residual_42.txt.xz) and [seed 7](shared_dense_residual_7.txt.xz) archives each contain 341 masks. Use an existing directory with unused output filenames.
