# What material remains outside the expected parts?

After [whole-component localization](SITE_RECOLORED.md), two metal objects still had only partial warnings and one screw went completely undetected in both runs. A second screw had no overlap in one run. These objects share colors with the tray or its normal contents. A global check for previously unseen colors has little evidence to work with.

## Learning the reference

The fixed layout already supplies the expected number of components, the learned material weights and a median silhouette. We sample healthy images and find the strongest and weakest median color channels on that material. On these trays the channels were red and blue. We divide the channel difference by the stronger channel plus 15 to reduce sensitivity to brightness. Otsu's method set a threshold of 90/255 in both fits.

We join nearby pieces of familiar material before excluding the expected number of large components and their surroundings. We then search the remaining area for connected regions above the color threshold. Early trials highlighted long tray dividers. We now measure the number of pixels remaining after shrinking the region by three pixels. This favors solid regions over long thin edges. We require more interior pixels than on any healthy training or validation photo. The limits were 40 and 26 pixels.

For the outline we use a lower color threshold and a narrower exclusion around the original components. We keep only areas connected to the initial evidence. We require at least half the usual component area and reject regions mostly accounted for by the normal material. A replacement must cover at least half of any existing warning without shrinking it. These choices removed an alarm on healthy tray 112 and avoided expanding a correct warning on 053. The neighborhood sizes, thresholds and outline decisions are engineered and were developed with benchmark feedback.

## Pushpin results

Each pair lists seeds 42 and 7 on the same 310 photos.

| Method | Pooled structural Dice | Mean per damaged photo | Complete misses |
|---|---:|---:|---:|
| Previous | 75.966 / 76.745% | 71.322 / 71.951% | 4 / 6 |
| Recovered region | 81.139 / 81.973% | 74.476 / 75.342% | 3 / 4 |
| One-pixel margin | 81.711 / 82.535% | 74.694 / 75.561% | 3 / 4 |
| Two-pixel margin | 81.160 / 81.974% | 74.443 / 75.310% | 3 / 4 |

The one-pixel version changed only structural cases 050, 056, 058 and 059. Healthy alarms stayed at one and two of 138. Logical Dice stayed at 91.390% and 91.620%. The method depends on reliable separation of the recurring material from the surroundings. Objects with a very different color direction or a narrow outline may be missed.

For reproduction compare the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on pushpins omitting `--axis-paths`, with and without `--unassigned`. Only the fixed layout route uses this option.

Two fresh fits reproduced the replay's aggregate predicted, annotated and correctly localized areas, mean and pooled Dice, misses and healthy alarms. The other four products retain their prior counts. All 1,167 tests matching `test_site*.py` passed.
