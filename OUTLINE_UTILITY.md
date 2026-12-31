# Can healthy photos decide when to use a color outline?

The [additional texture experiment](REMAINING_REGIONS.md) produced five healthy alarms when we let it inspect every remaining region. We had restricted it to products where the surface classifier found a winner among competing regions. That rule happened to select breakfast boxes. It did not measure whether the color outline helped.

The optional replacement runs a practice test on each remaining region. A region can qualify even when the earlier selector found no winner. The decision uses the average change in Dice on artificial damage. Positive change enables the extra texture check. A tie or loss skips it. The system uses the same procedure across products, without a category name or a supplied compartment boundary.

## Practice test

We estimate a smoothed color histogram from every third healthy training photo inside each discovered region. In each healthy validation photo we draw a location from the region and simulate four kinds of damage. We use a cut, a change in shading or surface appearance, a patch copied from elsewhere in the photo and an area filled with a random color. The last two edits have softened elliptical boundaries. Each type gets a separate location.

We know the edited pixels. We approximate an imperfect warning by averaging their binary mask over 33 by 33 pixels, corresponding to the detector's 11 grid samples at three-pixel spacing. We retain values above 30% of the peak. We then compare the rough and color-based outlines against the known edit. This tests outline quality under simulated localization error. It cannot measure whether the detector would find the edit in the first place.

Across 305 validation photos and 32 random seeds this generated 39,040 edits. Each photo contributes one average change across its edits. The intervals use 5,000 paired bootstrap resamples of photos within a product. They describe the simulation with this mixture of edits and fitted histogram.

| Product | Mean rough Dice | Mean color Dice | Change in points | 95% interval | Use extra check |
|---|---:|---:|---:|---:|---|
| Juice bottle | 55.55% | 31.34% | −24.21 | −24.77 to −23.63 | No |
| Breakfast box | 55.64% | 56.70% | +1.06 | +0.36 to +1.75 | Yes |
| Screw bag | 55.59% | 53.73% | −1.86 | −2.49 to −1.23 | No |
| Pushpins | 55.61% | 48.65% | −6.96 | −7.40 to −6.52 | No |
| Splicing connectors | 55.59% | 25.83% | −29.76 | −29.99 to −29.52 | No |

## What changes on real photographs?

The fresh fit produced exactly the same selected records as the earlier competition rule. Both halves of the simulation seeds made identical product decisions. A single seed was unreliable. Breakfast boxes had a positive gain on 23 of 32 seeds and screw bags on six.

| Selection | Healthy alarms | Mean combined Dice per defective photo, seeds 42 / 7 |
|---|---:|---:|
| Skip the extra stage | 0/575 | 78.08 / 77.92% |
| Allow every remaining region | 5/575 | 77.16 / 76.86% |
| Omit the copied patch from validation | 2/575 | 77.73 / 77.51% |
| Use all four simulated edit types | 0/575 | 78.41 / 78.19% |

Omitting the cut or random-color edit removed the benefit on breakfast boxes. Omitting copied patches also enabled the extra check on screw bags and pushpins. The choice of synthetic edits matters. Their design, the smoothing model and the area protection rule remain engineered. The benchmark informed development. The archived replay uses earlier counts and one candidate region per product. The inference code evaluates candidate regions individually. Independent products and blind evaluation remain outstanding.

## Reproduce in the vision environment

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.outline_utility "${roots[@]}" | cmp - normal_parts_outline_utility_results.json
python -B -m normal_parts.outline_utility_results "${roots[@]}"
```

For inference fit `normal_parts.outline_utility.inspector(root)` in place of the previous additional-region inspector. Apply it to the image and the preceding boolean mask.
