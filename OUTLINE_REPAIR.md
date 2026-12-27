# Estimating the intact edge of a torn package

A torn corner exposes the same dark background as the area outside a bag. The earlier neural reconstruction found the opening, but extending its outline by a fixed margin sometimes included the surrounding background. On long shallow tears it could also stop before the ends of the tear.

## How the repair works

The [normal silhouette model](STABLE_OUTLINE.md) first identifies a gap. We examine all four sides of the typical foreground learned from normal photographs. Where a gap approaches an edge, we estimate the intact edge from the median positions of nearby foreground pixels on either side. We interpolate between two estimates, or carry a single estimate across a corner when only one side is available.

Inside this estimated boundary we follow connected background pixels near the gap. A second network trained with artificially rough patches adds evidence of frayed edges. We clip the result to the estimated foreground. The detector only replaces an existing warning if the larger of the two areas is at most 1.5 times the smaller. Without this check a small gap near the edge could replace a valid warning elsewhere. Comparing area alone cannot guarantee spatial agreement.

## What the experiments showed

We also trained ridge regression models on normal edge segments. They predict five edge positions from nearby heights, the length of the hidden segment and their interactions. On 1,422 sampled segments from 60 normal validation images, interpolation had a mean absolute error of 0.975 pixels. The fitted models had errors of 0.991 and 0.994 pixels. We retained interpolation for inference.

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous result | 82.66% | 81.90% |
| Replace without checking area | 81.74% | 80.13% |
| Fixed margin with roughness evidence | 82.64% | 82.17% |
| Interpolation with two-pixel margin alone | 82.67% | 81.63% |
| Same margin with roughness evidence | 83.93% | 82.94% |
| Fitted edge with three-pixel margin and roughness evidence | 83.95% | 82.97% |
| Interpolation with three-pixel margin and roughness evidence | **84.03%** | **83.01%** |

The selected repair improved the same 11 outlines in both runs. Mean Dice per damaged bag rose from 68.78% to 69.82% and from 67.85% to 68.66%. It did not recover empty predictions. The detector still completely missed 10 and 11 of the 82 damaged bags. Logical predictions and alarms on good bags were unchanged. The other four products retain their earlier archived results.

The method assumes locally straight boundaries. The neighborhood sizes, margins and area check were chosen during retrospective development. A blind evaluation remains necessary.

## Reproduce

Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.outline_repair_check .artifacts/cross/screw_bag /tmp/repair "$seed"
done
python -m normal_parts.outline_repair_results /tmp/repair
python -m unittest tests.test_outline_repair
```

Omit the directory argument to replay the committed candidate counts. The check uses the existing stable foreground eligibility test. Only screw bags qualified among the five collections.

Fresh fits of both networks and the regression models reproduced all 341 test records at each seed, including candidate pixel counts. We also checked the selected projections against the live repair function using the earlier warning areas. This verifies the replacement masks and area decisions. It does not reconstruct the unchanged earlier masks.
