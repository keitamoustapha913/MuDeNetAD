# Can an inventory check recover defects that a surface model misses?

A screw bag can contain familiar metal parts in the wrong quantities. In the [material study](SHARED_PATCH_MATERIAL.md), the combined color and mixture model touched just 0 / 1 of 137 logical bag defects. A separate [inventory study](SHARED_PATCH_RECOUNT.md) touched 88 / 85, but most physical damage went unnoticed. We integrated both paths and evaluated the resulting masks on all five collections. The main inspector is unchanged.

## One evaluation from healthy photos

- **Surface.** Train a shared network on artificial color shifts and another on moved groups of similar patches. Compare local proportions with a group-specific reference only when the [healthy comparison](SHARED_PATCH_RELEVANCE.md) improves prediction at all four scales. Combine color and material warnings.
- **Inventory eligibility.** Learn patch similarity from healthy crops across the five products. For each collection, check whether compact objects recur in stable quantities in both training and validation. When they do, learn how many objects of each appearance normally occur together. Look for recurring lengths among the remaining objects. If no stable inventory and length model are available, keep the surface predictions.
- **Inventory masks.** Check compact object counts, their mix, and the sizes and amount of remaining material. Recheck apparent shortages with a network trained on partly covered parts. Use a smaller warning when it recovers a part near an original proposal. For a replacement, highlight the interval between the observed and expected ends when possible. A shortage can still produce a warning covering the whole enclosure.

The inventory path uses the first 96 healthy training images of each product. The surface path uses 192 for its references and the next 96 for artificial edits. Each path uses healthy validation images for calibration. Collection names identify files and reports. No category names, product coordinates or real defect labels determine the routing. The two paths train separately. The eligibility tests and the rules below are hand-designed.

## What happens when warnings disagree?

The [report](shared_patch_joint_results.txt) compares every method with the surface prediction for the same photo and seed.

| Method | Output when an inventory model is available |
|---|---|
| surface | Color and material masks together |
| inventory | Inventory mask alone |
| union | Every pixel marked by either path |
| count_first | Use the inventory mask if it contains a warning, otherwise the surface mask |
| surface_first | Use the surface mask if it contains a warning, otherwise the inventory mask |
| color_first | Use the first nonempty mask in the order color, inventory, material |

When no inventory model qualifies, every combined method returns the same surface mask. A missing model differs from a model predicting an empty mask. We report the inventory-only control only for eligible collections.

A hit requires at least one correct pixel. Gains and losses compare hits on the same photos. Pooled Dice includes healthy false positives and gives larger regions more weight. Mean Dice gives each defective photo equal weight. The 575 healthy photos appear in all three score groups and count once in each comparison.

## Results for screw bags

Only screw bags qualified for the inventory path in both runs. The other four collections retained their previous masks. Each pair shows seeds 42 and 7 on the same photos. Dice percentages in the table are pooled.

| Method | Logical hits of 137 | Logical Dice | Physical hits of 82 | Structural Dice | Combined Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|---:|---:|
| Surface | 0 / 1 | 0.000 / 0.030 | 25 / 29 | 26.760 / 28.543 | 1.322 / 1.409 | 2 / 2 |
| Inventory | 88 / 85 | 85.460 / 85.522 | 9 / 7 | 1.868 / 1.655 | 80.805 / 81.721 | 3 / 3 |
| Union | 88 / 85 | 85.431 / 85.496 | 32 / 34 | 10.867 / 12.966 | 80.297 / 81.271 | 5 / 5 |
| Inventory first | 88 / 85 | 85.431 / 85.495 | 28 / 31 | 7.266 / 9.527 | 80.498 / 81.493 | 5 / 5 |
| Surface first | 88 / 85 | 85.431 / 85.470 | 32 / 34 | 12.833 / 15.879 | 81.165 / 82.138 | 5 / 5 |
| Color first | 88 / 85 | 85.431 / 85.470 | 32 / 34 | 13.641 / 16.998 | 81.469 / 82.422 | 5 / 5 |

Color first had the highest combined Dice of the tested combinations. It beat the earlier isolated inventory model by 0.664 / 0.701 percentage points. It found 23 / 27 more damaged bags than inventory alone and 7 / 5 more than the surface path. Its mean logical Dice per defective bag was 48.108 / 47.007%, far below the pooled score. It still missed 49 / 52 logical defects.

### Why did physical overlap fall compared with the surface model?

Both paths warned on six damaged bags per run. Giving inventory priority lost 4 / 3 physical hits the surface model already had. Giving color priority kept those hits. The bigger problem was damage with no color alarm. A partly broken object can still look absent, causing an inventory warning across the entire bag.

A separate count of the color-first predictions shows how a few large masks affected structural Dice. We included all damaged and healthy bags. Each whole-bag mask covered 146,170 pixels.

| Measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Whole-bag warnings | 3 | 2 |
| Actual defect pixels in those photos | 2,450 | 1,919 |
| False positive pixels from those warnings | 436,060 | 290,421 |
| All false positive pixels | 592,423 | 434,166 |
| Share from whole-bag warnings | **73.61%** | **66.89%** |

The pixel area was used to audit saved predictions only. The next experiment should test whether surviving edges and texture support the presence of a damaged part before reporting a shortage.

## Results across five products

Counts use the same test photos for both methods. Mean combined Dice gives equal weight to all 993 defective photos in each run, calculated from the reported category means.

| Method | Logical hits of 561 | Physical hits of 432 | Mean combined Dice | Healthy alarms of 575 |
|---|---:|---:|---:|---:|
| Surface | 177 / 182 | 160 / 166 | 17.42 / 18.36% | 35 / 27 |
| Color first | 265 / 266 | 167 / 171 | 24.21 / 24.94% | 38 / 30 |

The full inventory path was active for only one product. This makes the improvement specific to screw bags on this benchmark. The combined approach remains a hybrid system and the comparison of priority rules is retrospective. No blind evaluation has established generalization.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_joint \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_joint_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_joint tests.test_shared_patch_family tests.test_shared_patch_recount tests.test_shared_patch_anchor
```

A separate evaluation saved the three paths’ binary predictions in packed form, reloaded them, applied the priority rules independently and used OpenCV pixel counts. All 156 report rows matched the fresh end-to-end run. The surface scores reproduced the preceding material and reference choice studies. The inventory-only scores matched the obscured training with agreement in the recount study. The independent count checks scoring and mask combination, while both evaluations use the same underlying trained model implementations.
