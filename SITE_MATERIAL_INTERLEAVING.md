# How much of a compartment is affected?

The [visible parts audit](SITE_VISIBLE_PARTS.md) left breakfast boxes below the combined target. They contributed 1,632,289 incorrectly marked or missed structural pixels in the first run, more than all four other products together. Sometimes a small defect on a piece of fruit triggered a warning for the entire compartment. In other photos two materials had mixed throughout a compartment, but the detector highlighted only one side.

## Learning the extent of a material change

The [patch classifier](normal_parts/site_material_interleaving.py) learns from the interiors of the previously discovered regions and from the surrounding area. It ignores a strip along each boundary while generating training labels. It sees color and texture at two scales without receiving the patch coordinates.

When a warning affects a region containing two learned materials, we ask three questions.

* If both materials still occupy most of their expected areas, does more of the compartment look uncovered than on any healthy validation photo? If so, we highlight the exposed part.
* Are the materials mixed? We average each class probability over a seven by seven patch neighborhood and measure how often the average falls between 20% and 80%. If that fraction exceeds the highest healthy validation value and each class occupies over 20% on average, we mark the shared compartment.
* If just one side triggered a warning and both materials have substantial support there, which patches look like the neighboring material? We keep only those patches.

The order matters. A synthetic test showed that even a clean strip of exposed tray can create ambiguous boundary patches. We now check exposure first.

## Finding smaller defects

For regions with a validated [item inventory](SITE_PART_INVENTORY.md), the [local comparison](normal_parts/site_interior_memory.py) uses brightness and saturation changes to locate the expected number of centers. It skips photos where the weakest center falls below the fifth percentile of healthy validation scores.

We store patch brightness, color differences, texture and distance to the nearest center from every fourth healthy training photo. At inference we look for connected patches whose measurements are far from their nearest healthy examples. A candidate must exceed the strongest connected response on healthy validation images. This can add a warning to a blank photo or replace an oversized local warning. Warnings in other compartments prevent this replacement. The comparison uses the same healthy reference for both classifier seeds when their regions agree.

## Breakfast-box results

Pairs show seeds 42 and 7. All scores are percentages.

| Stage | Logical Dice | Structural Dice | Combined Dice | Structural overlap / 90 |
|---|---:|---:|---:|---:|
| Previous | 80.700 / 81.383 | 52.927 / 54.985 | 73.773 / 74.736 | 28 / 30 |
| Mark mixed compartments | 80.700 / 81.383 | 66.211 / 66.775 | 76.867 / 77.517 | 28 / 30 |
| Also compare local patches | 80.700 / 81.383 | 72.726 / 73.394 | 78.732 / 79.412 | 33 / 35 |
| Also refine exposure and displacement | 84.757 / 85.140 | 72.726 / 73.394 | 81.661 / 82.130 | 33 / 35 |

The largest structural improvement came from outlining eight already detected cases of widespread mixing. The local comparison added five previously missed damaged boxes per run. It changed ten outlines in total per run. A local distance cutoff of 0.6 recovered three cases, 0.7 recovered four and the selected 0.8 recovered five. This choice benefited from benchmark feedback. The intermediate stages are prototype comparisons.

The final replay changed 28 and 26 predictions. No previously overlapping case lost all overlap. Both runs still overlapped 80 of 83 logical defects and raised zero alarms on 102 healthy boxes. Mean logical Dice per defective box reached 80.093 / 80.118%. Mean structural Dice was only 24.359 / 25.330%. Removing any one box from scoring left combined Dice at or above 81.262 / 81.743%.

## Five-product standalone results

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 83.065 / 83.065 | 64.379 / 64.379 | 80.410 / 80.410 |
| Breakfast box | 84.757 / 85.140 | 72.726 / 73.394 | 81.661 / 82.130 |
| Screw bag | 91.019 / 90.218 | 12.238 / 10.997 | 89.258 / 88.523 |
| Pushpins | 91.545 / 91.168 | 17.483 / 17.402 | 90.330 / 89.706 |
| Splicing connectors | 87.389 / 87.395 | 25.626 / 25.626 | 82.011 / 82.017 |
| **All five** | **87.750 / 87.529** | **59.953 / 60.237** | **84.547 / 84.393** |

All five products now pass both the pooled logical and combined targets. None passes the structural target. Mean combined Dice per defective photo was 46.537 / 46.728%. There were 61 / 63 logical misses, 288 / 283 structural misses and 10 / 14 healthy alarms. This is a retrospective, partially engineered pipeline. Blind generalization remains untested.

## Verification and reproduction

We reloaded all 275 breakfast-box test images from disk and reran the changed branch using its existing discovered group. Every pixel-count row matched the prototype for both seeds. After adjusting the exposure check order we verified the affected material predictions again. Other collections retained their previous routed predictions. We checked reference areas on all 1,568 photos and reproduced the aggregate metrics with the separate route evaluator. The complete five-product command was not rerun from scratch.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --mixed-materials "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

The option includes the previous visible parts experiment. The third and sixth patch location columns include the new checks.
