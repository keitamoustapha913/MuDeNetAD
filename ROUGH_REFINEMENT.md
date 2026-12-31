# Can an outline improve using examples from other products?

The [learned depth search](REGION_DEPTH.md) located four previously missed defects in breakfast boxes. Its scores are averaged across an 11 by 11 grid window. A broad warning can include healthy pixels on one side while missing part of the damage on the other.

We tested whether a small convolutional network could reposition a fixed number of highlighted pixels. This isolates placement from size. For example, on photo 059 the original prediction covered 1,494 pixels and overlapped 616 of the 823 defective pixels. The transferred refiner kept 1,494 pixels and placed 697 correctly. It still marked 797 healthy pixels.

## What the network sees

From each product we sample 16 patches from each of 32 healthy training photos. We simulate cuts and changes in surface shading, then blur, shift and threshold the known damage to create an imprecise warning. Two networks with different initializations learn to reconstruct the simulated damage from the patch colors, local contrast and rough warning. At inference we average their probabilities. We rank pixels in a 96-pixel square and keep as many as the original mask contained. Empty masks and warnings extending outside the crop pass through unchanged.

The optional refiner only handles new region-depth alarms when earlier predictions were empty. The region detector still learns from healthy photos of the target product. In the transfer experiment only the outline networks exclude that product. Both upstream runs use the same pair of refinement networks.

## Simulated validation edits across five products

The pooled refiner trained on all five categories. Each validation group has four edits on each of 32 healthy photos. We use the same sequence of artificial shapes and perturbations across categories, so the coarse Dice is identical. Intervals describe changes in percentage points across 5,000 paired bootstrap resamples of photos within each product. They condition on these fitted networks and simulated edits.

| Product | Coarse mean Dice | Refined mean Dice | 95% interval for change |
|---|---:|---:|---:|
| Juice bottle | 59.98% | 60.95% | +0.61 to +1.41 |
| Breakfast box | 59.98% | 61.02% | +0.63 to +1.51 |
| Screw bag | 59.98% | 60.85% | +0.54 to +1.26 |
| Pushpins | 59.98% | 60.72% | +0.36 to +1.18 |
| Splicing connectors | 59.98% | 59.99% | −0.52 to +0.51 |

The connector result is inconclusive. The refiner trained on the four other products reached 60.86% on simulated breakfast box damage, with a change interval of +0.46 to +1.36 points.

## Real damage on the familiar benchmark

Only breakfast boxes qualified for the upstream region search. The table shows mean Dice across the same four affected photos in each run.

| Input to the outline stage | Seed 42 | Seed 7 |
|---|---:|---:|
| Original region masks | 59.38% | 59.13% |
| Train with all five products | 60.18% | 59.80% |
| Train without breakfast boxes | 61.35% | 61.60% |
| Same transfer networks with a 51-pixel image blur | 59.41% | 59.08% |

Transfer improved 057, 059 and 073. Photo 058 fell from 71.91% to 71.06%. Blurring the image while holding the warning fixed removed most of the average gain. This supports a contribution from local appearance. The two training sets also differ in size, so the comparison cannot establish that excluding breakfast boxes is generally better.

The [five-product replay](FIVE_PRODUCT_PROGRESS.md) uses archived earlier counts. Real defects informed the comparison and choice of area preservation. Four photos provide little evidence about performance on unseen production data. The refiner cannot recover completely missed defects or correct a poor area estimate.

## Reproduce in the vision environment

Training samples follow the order of the roots below.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.rough_refinement_check "${roots[@]}" | cmp - normal_parts_rough_refinement_results.json
python -B -m normal_parts.rough_refinement_results "${roots[@]}"
```

For live inference, use `normal_parts.rough_refinement.models` with the concatenated training patches from the other products. Pass those models to `rough_refinement.inspector(root, seed, nets)` in place of the earlier region-depth inspector.
