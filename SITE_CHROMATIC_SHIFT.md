# Learning to spot local color changes

A bag can contain every expected part and still have a stain. The [package review](SITE_PACKAGE_SURFACES.md) missed faint marks that barely changed local texture. Some healthy reflections also looked unusually colorful.

## Training and decisions

The [color network](normal_parts/site_chromatic_shift.py) uses the same procedure for each collection. It receives no product names or annotated defects. At each sampled location it sees the position and two neighborhood sizes. Each neighborhood supplies a brightness channel and two color differences. During training we randomly shift the color differences together at the two scales. A small neural network learns to distinguish these examples from the original observations.

A bright reflection sometimes changes the three color channels in nearly equal steps. We require both a high network score and a departure from that pattern. We measure the largest connected patch passing both checks on each healthy validation photo. A new patch must exceed twice the largest validation area and contain at least four sampled points. We then include adjacent pixels with weaker evidence.

The first version sometimes replaced precise pushpin outlines with color spilling beyond the defect. Pushpin structural Dice fell to 74.30% and 73.13%. We now preserve existing outlines when normal colors already vary more than the maximum synthetic shift at the 99th percentile of sampled channel ranges. On products with less color variation, we also preserve large existing warnings and reject weakly supported expansions. These safeguards and the thresholds are engineered. We inspected benchmark errors to develop them.

## Screw bag results

Pairs show training seeds 42 and 7 on the same photographs.

| Metric | Package review | With color network |
|---|---:|---:|
| Pooled structural Dice | 51.839 / 47.112% | 57.659 / 52.137% |
| Mean structural Dice per damaged photo | 35.362 / 32.010% | 48.126 / 45.464% |
| Structural misses out of 82 | 36 / 38 | 25 / 25 |
| Pooled combined Dice | 90.405 / 89.531% | 90.524 / 89.605% |

Both runs changed the same 18 bag photos. Eleven and thirteen previously missed defects gained overlap. The remaining 25 misses in each run show that color alone cannot explain all damage.

## Standalone results across all five collections

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 83.065 / 83.065% | 64.379 / 64.798% | 80.410 / 80.462% |
| Breakfast box | 84.757 / 85.140% | 72.726 / 73.394% | 81.661 / 82.130% |
| Screw bag | 91.109 / 90.293% | 57.659 / 52.137% | 90.524 / 89.605% |
| Pushpins | 91.545 / 91.168% | 78.764 / 77.052% | 91.343 / 90.949% |
| Splicing connectors | 87.389 / 87.395% | 86.574 / 86.430% | 87.345 / 87.343% |
| **All five** | **87.779 / 87.553%** | **71.563 / 71.663%** | **86.029 / 85.846%** |

The network also recovered three and two damaged connectors and three damaged bottles at seed 7. The seed 7 connector outlines included enough extra pixels to reduce pooled structural Dice by 0.05 percentage points despite recovering two cases. No individual Dice score fell. Breakfast boxes and pushpins were unchanged.

Structural misses fell from 201 and 207 to 187 and 189 of 432 damaged products. Logical misses stayed at 61 and 63 of 561. Healthy alarms stayed at 10 and 14 of 575. Mean combined Dice per defective photo reached 57.434% and 56.962%. Eleven of 15 pooled targets pass.

## Verification and reproduction

We trained this stage on all five collections at both seeds and ran it on all 1,568 photos using the previous standalone pixel counts. Each accepted change matched an independently trained exploratory run on cached images in predicted area, reference area and overlap. We checked reference areas on every photo, verified unchanged healthy counts and recomputed aggregate metrics with a second evaluator. Earlier stages were not retrained. The tests use the same familiar benchmark, so blind generalization remains unverified.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --chromatic-shift "${roots[@]}"
python -m unittest discover -s tests -p test_site_chromatic_shift.py -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```
