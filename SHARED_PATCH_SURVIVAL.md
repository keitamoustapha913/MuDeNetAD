# Is a part missing or damaged?

A screw without a head still has a shaft. In the [standalone inventory experiment](SHARED_PATCH_JOINT.md), the detector sometimes treated damage as a shortage and highlighted the entire bag. Just three such warnings in seed 42 and two in seed 7 caused 73.61% and 66.89% of the false positive pixels in the structural evaluation.

## What changed

The new check looks for evidence of a surviving part before accepting a whole-bag warning. The same selection procedure ran on five products. Only screw bags qualified for the inventory check in both runs. The procedure requires recurring compact objects, an identifiable ring and two expected elongated parts. These are engineered assumptions. The detector never receives a product name as a feature or a hand-drawn location.

- **Blocked opening.** Learn the inner and outer radii from healthy parts. Check whether a narrow group of neighboring rays inside an opening is brighter than anything seen in the healthy reference photos.
- **Broken rim.** Train a network on simulated gaps and flag unusually long runs of missing rim. For either circular check, even the weakest expected center must have more edge support than the strongest extra candidate in any healthy reference photo.
- **Missing end.** When a long part appears missing, remove the compact parts and the first matched long part from consideration. Compare remaining texture with the typical strongest and second strongest responses in healthy photos. Estimate the damaged end from the changing width of a surviving shaft.

The new thresholds use 96 healthy training photos and 60 healthy validation photos for bags. The rim network fits on the training subset. The existing color warning keeps priority. With no color warning, a specific inventory outline stays in place. Where the inventory warning covers the whole bag or is empty, the first available local warning wins in the order above. The existing material check remains the fallback.

## Results on 341 bags

Each pair shows seeds 42 and 7. Pooled Dice measures pixel overlap across the collection, including false positives on healthy photos. The mean gives equal weight to each defective photo. A hit requires at least one correctly highlighted pixel.

| Measure | Previous | Narrow whole-bag warnings only | Also check empty inventory predictions |
|---|---:|---:|---:|
| Logical Dice | 85.431 / 85.470% | 85.431 / 85.470% | 85.431 / 85.470% |
| Structural Dice | 13.641 / 16.998% | 29.925 / 31.231% | **30.641 / 32.211%** |
| Combined Dice | 81.469 / 82.422% | 84.051 / 84.169% | **84.063 / 84.183%** |
| Mean structural Dice per photo | 14.522 / 17.655% | 16.861 / 19.879% | 20.609 / 25.086% |
| Physical hits of 82 | 32 / 34 | 32 / 34 | 36 / 41 |
| Logical hits of 137 | 88 / 85 | 88 / 85 | 88 / 85 |
| Healthy alarms of 122 | 5 / 5 | 5 / 5 | 5 / 5 |

Most of the pooled structural improvement came from shrinking overlarge warnings. Looking at empty inventory predictions recovered four and seven additional physical cases. The [full report](shared_patch_survival_results.txt) also tests each check separately. A gap check alone recovered three and five cases, while the end check improved the outline without increasing hits.

Carrying forward the four inactive categories from the joint evaluation gives 171 / 178 physical hits out of 432, 265 / 266 logical hits out of 561 and 38 / 30 healthy alarms out of 575. The standalone experiment still misses at least half the damaged bags in both runs. The main inspector is unchanged.

Development included inspecting benchmark errors and comparing opening sizes and angular windows on known failures. The model learned from normal photos and synthetic damage. The results are retrospective and need blind evaluation.

## Reproduction

Run from the repository root with the five datasets in the locations below.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_survival \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_survival_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_survival tests.test_shared_patch_joint
```

All 36 numeric rows from fresh training matched a replay using saved intermediate predictions. A separate OpenCV recount using the same local damage candidates and independently applying the priority rules also matched every row. The four inactive categories produced eight status lines. This checks scoring and reproducibility on the same photographs.
