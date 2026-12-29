# Finding weak changes across a connector housing

The [wire inspection](SITE_SPAN_DETAIL.md) left one complete miss at seed 42. On damaged connector 019 the fine detail network produced scattered warnings. Its original rule required strong responses to touch. At seed 7 the outline covered just 407 of 1,166 annotated pixels.

## What changed

We align each housing to its learned reference and measure brightness, local detail and horizontal and vertical gradients at three scales. At each position we estimate which combinations occur together on healthy training parts of the same type. A regularized Mahalanobis distance measures how far a combination lies from that distribution. We smooth the distances and divide by the largest smoothed value on healthy validation parts of that type.

The new rule lets separated neural warnings support each other within a connected region above 80% of that maximum. At least one smoothing window's worth of pixels (225) must exceed both the validation maximum and the existing neural threshold of 1.5. We retain the original neural outline when no region qualifies. Earlier nonempty predictions are untouched.

This rule uses learned appearance and an engineered agreement threshold. The 80% outline and required support were chosen after inspecting benchmark behavior. These are retrospective results.

## Paired replay

We refitted the original models and matched every [baseline count](site_span_detail_counts.csv) on 312 photos at both seeds. We then fitted the new local distributions on healthy parts, reused those neural models and repeated prediction. Only two masks changed per seed. The [updated counts](site_joint_detail_counts.csv) include all photos.

| Structural photo | Seed | Previous Dice | Joint Dice | Correct pixels | Predicted pixels | Annotated pixels |
|---|---:|---:|---:|---:|---:|---:|
| 013 | 42 | 60.11% | 65.56% | 1,327 | 2,476 | 1,572 |
| 013 | 7 | 58.51% | 62.76% | 1,264 | 2,456 | 1,572 |
| 019 | 42 | 0.00% | 59.44% | 770 | 1,425 | 1,166 |
| 019 | 7 | 33.75% | 57.89% | 743 | 1,401 | 1,166 |

Removing the neural agreement condition on previously empty predictions gave the same outline on 019 at seed 42 but flagged 439 pixels on healthy photo 099. At seed 7 that healthy photo drew a 437-pixel false alarm. The joint check left both healthy predictions empty.

Mean structural Dice rose from 67.08% and 67.57% to 67.85% and 67.91%. Every damaged connector now has at least some overlap at both seeds. Partial outlines remain a substantial problem. Use the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) with `--part-detail joint` and compare against `--part-detail aligned`.

Fresh end-to-end connector runs with joint detail and without contact completion reproduced all 624 per-photo records across both seeds.
