# Learning where a repeated component is damaged

Three screw bag warnings covered 25,080 pixels in each run. The corresponding defects occupied just 1,552 pixels. A broken rim, a blocked opening and a different type of ring had confused the inventory check. Highlighting several parts at once gave very little information about where to look.

## Training on intact parts

The [component review](normal_parts/site_component_edits.py) reuses the locations and scale discovered by the template model. It measures the brightness of normal patches at increasing distances from their center. A consistently bright band around a dark center provides a way to make realistic practice examples. Without that pattern the review declines.

We use 1,440 patches from the 360 normal bags. A quarter stay unchanged. For the others we remove a section of the rim, put a bright strip across the opening or change the color and texture of the band. We know which pixels changed because we made the edits. A small convolutional network learns three separate pixel masks from brightness, color difference and distance from the center.

At inspection time we check for a break in the rim, unusual variation inside the opening or unusual material on an extra item. The limits come from normal training and validation images. When an extra item resembles the normal ones, we retain the inventory decision. A strong gap can raise a new warning. A subtler gap or obstruction needs a broad existing warning. The network predicts the outline, which we project back into the original image.

The editing operations, comparison rules and confidence cutoffs are hand-designed. The network does not decide which kind of inspection to use. We inspected test failures during development. A blind test is still needed.

## Screw bag results

Pairs show seeds 42 and 7 on the same 341 bags.

| Metric | Previous standalone model | With component edits |
|---|---:|---:|
| Pooled logical Dice | 91.109 / 90.293% | 91.109 / 90.293% |
| Pooled structural Dice | 57.659 / 52.137% | 62.630 / 56.665% |
| Pooled combined Dice | 90.524 / 89.605% | 90.675 / 89.758% |
| Mean structural Dice per damaged photo | 48.126 / 45.464% | 53.002 / 50.057% |
| Damaged photos with overlap out of 82 | 57 / 57 | 60 / 60 |

Both runs changed seven photos. On the three broad warnings, predictions shrank from 25,080 pixels to 1,382 and 1,722 pixels. The smaller masks also lost some true pixels. For example, on the broken rim the first run covered only 69 of 204 annotated pixels, down from 204. Its Dice still rose from 5.47% to 43.67% because the prediction shrank from 7,250 pixels to 112.

Twenty-two damaged bags still have no overlap in each run. Defects away from the recurring compact parts, including foreign objects, need separate investigation.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.440% | 88.376% |
| Pooled structural Dice | 85.299% | 84.137% |
| Pooled combined Dice | 88.174% | 88.004% |
| Mean combined Dice per defective photo | 65.304% | 64.749% |

The first aggregate structural score crossed 85%. Both runs still fall short on pushpins and screw bags, leaving 13 of 15 product-level targets met. There were 131 and 135 complete structural misses across 432 damaged products. The largest remaining screw bag errors include two foreign objects that are difficult to separate from the packaging and nearby hardware. Healthy false alarms also contribute 23,845 and 28,501 pixels to the pooled denominator.

## Verification

We trained the new review twice per seed. The first evaluation used cached template locations and prior mask areas. The second reloaded the screw bag photos and reran the integrated template, profile, visible part and package stages using the existing discovery and transfer inputs. All pixel counts matched before the shared color review. We applied the color review and independently recounted the seven changed masks against their annotations. On damaged bags the final predictions covered 126,025 and 129,179 pixels, overlapping 93,302 and 86,629 of the 148,078 annotated pixels. No individual Dice score fell. The 122 healthy and 137 logical cases retained their previous counts.

We reused the other four products from the [previous evaluation](SITE_CELL_RECONSTRUCTION.md) and verified reference areas for all 1,568 photos. This was a targeted replay. For a full run, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --component-edits "${roots[@]}"
python -m unittest discover -s tests -p test_site_component_edits.py -q
python -m unittest discover -s tests -p test_site_visible_parts.py -q
python -m unittest discover -s tests -p test_site_package_surfaces.py -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```
