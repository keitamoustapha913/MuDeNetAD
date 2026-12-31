# Learning to recognize damage near a component edge

The [previous replay](PAIR_COMPATIBILITY.md) missed the same 17 physically damaged connectors at both seeds. Several had a chipped edge or a corner at an unusual angle. The [earlier aligned inspector](normal_parts/site_aligned_support.py) zeroed a margin of 15 pixels around the aligned tile. Damage that crosses this boundary can lose part of its evidence. Other stages also contributed to the misses.

## Training exercise

We use the existing discovery of two supports and register them against healthy examples. Only connectors qualified. The fixed discovery seed was 42. The detector found three size groups with 240 healthy training crops each. A single convolutional network per run learns across all groups. Each input includes the observed color, the usual color at each location, its normal variation and the standardized difference.

During practice, we shift a small elliptical region of a healthy crop by a random distance and angle relative to the surrounding material. The ellipse can cross the edge of the component. We blend the shifted pixels with the originals and mark pixels whose appearance changed enough. The network learns to outline those changes. The model sees no real defect labels during training.

We add positive scores within each connected region and keep the strongest region per support. The maximum healthy score for its size group sets the threshold. Only a previously empty prediction can change.

## Why registration matters

With the original alignment, both networks recovered eight misses. On connector 015 they highlighted 4,039 / 4,490 pixels without touching the 885 annotated pixels. A damaged edge distorted the alignment, making the intact opposite side look abnormal. Allowing an affine correction everywhere produced three healthy alarms in each exploratory run.

We now try a small affine correction only after a warning. We keep it only if it reduces the average clipped contrast error and the revised warning still exceeds the original healthy limit. This step cannot initiate an alarm. The design was informed by inspection of benchmark failures and healthy test responses.

## Newly recovered connector outlines

| Structural photo | Dice in run 42 | Dice in run 7 |
|---|---:|---:|
| 012 | 80.43% | 70.00% |
| 014 | 50.89% | 51.15% |
| 015 | 69.81% | 72.45% |
| 017 | 70.01% | 70.51% |
| 018 | 74.50% | 76.52% |
| 020 | 82.40% | 83.84% |
| 030 | 41.58% | 43.06% |
| 032 | 31.52% | 30.27% |
| 036 | 73.81% | 73.62% |

These were the only changed photos. Both runs still missed eight damaged connectors. Predictions on 030 and 032 covered only part of the damage. The correction helped 015 and 017. For the other seven recovered photos the original projections stayed unchanged. See the [five-product summary](FIVE_PRODUCT_PROGRESS.md#damage-at-the-edges-of-recurring-parts).

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.part_displacement "${roots[@]}" | cmp - normal_parts_part_displacement_results.json
python -m normal_parts.part_displacement_results "${roots[@]}"
python -m unittest tests.test_part_displacement
```

The archive contains each group's alarm limit and each nonempty proposal's annotated area, correctly predicted area and total predicted area after a PNG round trip. The replay uses earlier counts and checks the annotation areas against the dataset. Support discovery, registration and the synthetic edits retain engineered assumptions. This is a retrospective experiment on known products.
