# When the spacing itself changes

On connector photo 023 the two visible parts of a support have spread apart. A cell check alone highlighted part of one position at seed 42 and missed it entirely at seed 7. A larger area is affected when the support changes shape.

The optional expansion check measures the difference between each support's height and the nearest learned normal height. On the 360 healthy training photos the largest positive difference was four pixels in both runs. The affected support measured 73 pixels against a learned height of 62. The detector flags an expansion beyond the observed training range before checking individual cells. It uses the learned depth and link width to include the rest of the support. It preserves any existing alarm and requires two detected ends.

This is a statistical decision on learned regions. The choice of measurement, rectangular footprint and order of checks are engineered. We investigated this error after looking at the test annotations.

## Paired replay on the same 312 connector photos

| Seed | Method | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Structural misses |
|---|---|---:|---:|---:|---:|---:|
| 42 | [Incoming](SITE_SPAN_RESIDUAL.md) | 94.022% | 84.468% | 93.550% | 46.788% | 31/85 |
| 42 | Expansion | 94.022% | 85.816% | 93.611% | 47.429% | 31/85 |
| 7 | Incoming | 93.994% | 83.716% | 93.487% | 45.874% | 33/85 |
| 7 | Expansion | 93.994% | 85.576% | 93.571% | 46.980% | 32/85 |

Fresh end-to-end fits from the original photos reproduced both expansion rows. Only photo 023 changed in each replay. The model highlighted 8,632 pixels there, with 8,112 correct out of 8,628 annotated pixels. Across all structural cases the predictions covered 223,529 and 223,954 pixels. Intersections were 207,372 and 206,974 out of 259,765 annotated pixels. Both runs had zero healthy alarms in 119 photos and missed 11 of 108 logical defects.

Both pooled structural scores exceed 85%. Crossing that threshold depends on one large defect. Over a third of damaged connectors still lack any correct pixels.

## Sensitivity check

We changed one end at a time in each of 60 healthy validation images, keeping the other side fixed. We counted a hit if the expansion check alone highlighted any part of the original box on the changed side. The two seeds gave the same counts.

| Local change | Overlapping warnings |
|---|---:|
| Original image, any warning | 0/60 |
| Expand by 2 pixels | 2/120 |
| Expand by 10 pixels | 120/120 |
| Contract by 10 pixels | 0/120 |

The extent limit uses training images only. The underlying paired support model already used the validation set to check that it could represent healthy examples. These digital resizings probe the measurement and do not establish accuracy on unseen physical defects.

## Reproduction

Append `--span-residual --expansion` to the [learned cell command](SITE_LINK_CELLS.md#reproduction). For the controls run the following commands.

```sh
python -m normal_parts.site_expansion_check /path/to/splicing_connectors
python -m unittest tests.test_site_expansion tests.test_site_span_residual tests.test_site_link_cells
```
