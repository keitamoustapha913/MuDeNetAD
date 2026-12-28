# Is a link really missing?

An unfamiliar wire color can make the original detector lose sight of a wire. It then marks the whole area between the two supports as missing. On structural photo 070, the first run marked 53,133 pixels for a 4,261-pixel defect.

The optional `--span-texture` check learns a second way to see the link. The existing detector identifies links in healthy training images. We sample equal numbers of small patches inside and outside those links, convert them to grayscale and subtract each patch's mean brightness. A neural network learns to distinguish the two textures. Patch size follows the measured width of healthy links.

Only a missing-link decision triggers this check. If a connected prediction crosses more than three quarters of the gap, we highlight that prediction. Otherwise the original decision stands. This continuity rule is hand chosen. Training uses no defect masks or product names.

## Splicing connectors

Each run covers 119 healthy, 108 logical and 85 structural photos. Pooled scores include healthy false positives.

| Seed | Method | Logical Dice | Structural Dice | Mean structural Dice per damaged photo | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Original | 94.022% | 14.767% | 7.963% | 89.918% |
| 42 | Texture | 94.022% | 20.824% | 12.394% | 91.438% |
| 7 | Original | 93.994% | 15.699% | 8.075% | 89.898% |
| 7 | Texture | 93.994% | 22.405% | 12.613% | 91.421% |

A fresh run from disk reproduced the texture scores for both seeds. In each paired replay the check narrowed six structural warnings. All 12 logical missing-link warnings stayed unchanged. On photo 070 the first run marked 2,975 pixels, of which 2,913 overlapped the annotation. It missed part of the wire inside the supports.

Both runs still missed 68 structural and 11 logical cases entirely. Neither raised a healthy alarm. The improvement comes from reducing excess area. These are retrospective experiments on the same photos used to diagnose the failure. The structural target is still 85%.

## Reproduction

Run once with the final flag and once without it. The command evaluates both seeds.

```sh
python -m normal_parts.site_inventory_check /path/to/splicing_connectors \
  --partial --local --unseen --fragment --interior --bare-ends \
  --arc-search --radial-scale direct --outline stat --span-texture
python -m unittest tests.test_site_span_texture tests.test_site_border_link tests.test_site_inventory_edges
```
