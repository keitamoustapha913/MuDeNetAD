# Learning how far a patch of surface damage extends

Across the [two previous replays](PANEL_DISPLACEMENT.md), 15 damaged breakfast boxes had no overlap in either run. A sixteenth, 064, had a good outline in run 42 and an empty prediction in run 7. Some defects look like a patch of missing skin. Others resemble a narrow cut or an ordinary recess around a stem.

## What we tried

We compared practice tasks using the same discovered items and segmentation network. Training on the [existing simulated split](normal_parts/surface_split.py) produced a stronger response on one healthy test box than on any remaining miss. A separate narrow curved slit simulator also recovered none at the maximum healthy training and validation response. Peak strength alone can be misleading. On 061, one promising response to the new exercise landed on the wrong piece of fruit.

The [new exercise](normal_parts/item_peel.py) removes part of the local texture inside a rough patch, changes its color relative to nearby healthy material and varies the brightness around the torn edge. We train two networks on 1,053 items from 351 healthy boxes, then average the two score maps. Each photo gets a warning only if its strongest response exceeds every healthy training and validation response. Earlier nonempty predictions always take priority.

## Learning the outline

For each of 186 healthy validation items we simulate one patch of damage. We try ten ways to expand the outline from the strongest point. Each setting specifies how far the network score may fall below the local peak. We keep the connected region containing that point and choose the setting with the best average overlap with the simulated patches.

| Boundary setting | First 186 edits | Fresh 186 edits | Real photo 064 |
|---|---:|---:|---:|
| Drop of 3, selected automatically | 72.93% | 68.77% | 64.11% |
| Drop of 4, used in the earlier indentation exercise | 68.87% | 66.21% | 72.42% |

The new edits use different random draws on the same healthy validation crops. The first two columns measure mean Dice on the network grid before applying the alarm limit. The last column measures Dice after mapping to the photo. The selected setting stayed at 3 with edit seeds 7, 123 and 2026. Its advantage on synthetic edits reversed on the one newly recovered real defect. We kept the choice made using healthy images.

## What changed

Only breakfast boxes met the existing discovery and resolution requirements. The new inspector recovered photo 064 in run 7. It highlighted 561 pixels, of which 543 fell within the 1,133 annotated pixels. Run 42 kept its earlier outline. The extra inspector is shared by both replays. It made 11 proposals before checking earlier results. Its proposal on 089 missed the damage entirely. The existing outline protected that photo in both runs. See the [five-product summary](FIVE_PRODUCT_PROGRESS.md#missing-surface-material). The healthy validation maximum of 2.011 was close to the healthy test maximum of 1.920. Using the second highest validation score and the training maximum would flag one healthy test photo.

We examined benchmark failures during development. The improvement is limited to one photo in one replay. We still need a better way to distinguish damaged areas from healthy stems, and a blind evaluation.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.item_peel "${roots[@]}" | cmp - normal_parts_item_peel_results.json
python -m normal_parts.item_peel_results "${roots[@]}"
python -m unittest tests.test_item_peel
```

The archive holds alarm limits, proposal pixel counts, separate training and validation maxima, the selected drop and its calibration curve. The fresh edit curve is logged separately. The replay checks annotations against archived counts from earlier stages.
