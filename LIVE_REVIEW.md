# What can the last seven checks find on their own?

The [five-product benchmark](FIVE_PRODUCT_PROGRESS.md) reuses saved pixel counts from earlier experiments. Those counts tell us how well previous predictions overlapped the defects. They cannot draw an outline on a new photograph.

The last seven checks now run together directly on photos. They learn from good training and validation images. Given a photo, they look for material along a path, incompatible pairs, displaced parts, dents, displaced panels and missing surface material, in that order. The first warning fills an empty mask. The final rim check can revise an existing outline while retaining separate warnings.

## Run on a photograph

From the repository root in the vision environment, use a fresh output path.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root=.artifacts/cross/breakfast_box
python -m normal_parts.live_review "$root" "$root/test/structural_anomalies/001.png" /tmp/rim.png
```

The optional `--prior` accepts a single-channel black and white mask (0 and 255) at the working resolution, 640 pixels on the longer side. With no prior the checks start empty. To reuse training across photos, call `Review.learn(root)[42]` with a Path and pass images from `normal_parts.data.read` to its predict method. Seed 7 is available too.

## Check the predictions

```bash
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.live_review_check "${roots[@]}"
```

The audit starts each image with an empty mask. It compares predicted area and correct pixel counts per photo against the seven archived checks applied to empty predictions. Equal counts can still describe different shapes.

Fresh predictions matched the archived counts on 1,568 photographs for both seeds. Neither run flagged a healthy photo. The table shows pooled combined Dice and how often the prediction touched the actual defect.

| Product | Seven checks 42 / 7 | Photos touched 42 / 7 | Full replay 42 / 7 |
|---|---:|---:|---:|
| Juice bottle | 22.47% / 22.92% | 113 / 114 | 88.28% / 87.69% |
| Breakfast box | 0.54% / 0.54% | 16 / 16 | 89.49% / 89.56% |
| Screw bag | 1.93% / 1.68% | 33 / 28 | 92.68% / 91.55% |
| Pushpins | 0% / 0% | 0 / 0 | 94.02% / 94.09% |
| Splicing connectors | 0.85% / 0.86% | 23 / 25 | 95.19% / 95.28% |
| **All products** | **4.94% / 4.99%** | **185 / 183** | **91.82% / 91.41%** |

These checks were designed to repair earlier predictions. Their standalone score cannot tell us their incremental benefit because several checks skip photos with existing warnings. The full replay still needs an end-to-end rerun from images. Pushpins provide a clear starting point. The earlier inventory replay already reached 78.97% / 80.71% combined Dice there, yet touched just 37 / 40 defective photos out of 172. Rebuilding those predictions will also let us check how much of each small defect survives the later stages.
