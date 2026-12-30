# Finding cuts and dents on repeated items

The [previous detector](SITE_ITEM_VACANCY.md) missed 30 and 32 of 90 damaged breakfast boxes. Inspecting the missed examples showed that many were small changes in the fruit surface. A dark patch alone can also be a healthy stem, and a bright patch can be a reflection.

## What the network learns

The [new review](normal_parts/site_depression.py) reuses the inventory detector's centers and estimated radius. It samples 96 × 96 views directly from the source photographs. No fruit coordinates or names are supplied. The regional branch selected breakfast boxes among these five collections.

We train the [surface network](normal_parts/site_item_injury.py) to outline an artificial depression in a healthy item. We displace the texture near an irregular curved line, brighten one side relative to the other, and vary noise and color. The unedited crops teach the network to leave normal features alone. The edits approximate a change in surface shape. They are hand-designed and do not simulate the physics of damage.

We inspect each item in four quarter turns and average the aligned scores. We repeat this with a 45-degree offset. We then check two quantities separately.

1. Take the lower of the two peak scores for the photo. The peaks can occur at different locations. This checks the strength of the warning across views, without enforcing spatial agreement.
2. At the original peak, measure average color in three surrounding windows. Find the three closest healthy training examples by standardized color distance. Subtract their highest positive peak response from the original score.

Both quantities must exceed their respective maxima on healthy validation images. We keep responses within four score units of the local average at the original peak. We group fragments separated by roughly half an item radius or less. When several fragments form the group containing the peak, we fill their convex hull before projecting it back to the photo. Only empty predictions can change.

## Why keep the checks separate?

Each row reuses the same trained networks. We measured how many previously missed damaged photos gained overlap and how many healthy photos received a new warning. Pairs show seeds 42 and 7.

| Check | Newly overlapping defects | New healthy alarms |
|---|---:|---:|
| Original peak only | 3 / 3 | 2 / 1 |
| Check rotated views | 3 / 3 | 1 / 0 |
| Compare similar healthy patches | 3 / 3 | 1 / 0 |
| Subtract healthy penalty from weaker view | 3 / 2 | 0 / 0 |
| Require both checks independently | 3 / 3 | 0 / 0 |

At seed 42 the view check removed the alarm on healthy box 003. Comparing with healthy examples removed the warning on 095. Combining the penalty and weaker view in a single score suppressed defect 074 at seed 7 even though it passed both checks independently.

## Breakfast-box results

| Structural measure | Before | After |
|---|---:|---:|
| Complete misses out of 90 | 30 / 32 | 27 / 29 |
| Mean Dice per damaged photo (%) | 47.597 / 45.017 | 49.575 / 47.048 |
| Pooled Dice (%) | 87.945 / 86.662 | 87.992 / 86.716 |

| Structural photo | Annotated pixels | Predicted pixels | Overlap | Dice (%) |
|---|---:|---:|---:|---:|
| 053 | 3,070 | 1,812 / 2,226 | 1,194 / 1,445 | 48.91 / 54.57 |
| 073 | 1,043 | 1,127 / 1,192 | 733 / 779 | 67.56 / 69.71 |
| 074 | 513 | 822 / 862 | 411 / 402 | 61.57 / 58.47 |

Keeping only the strongest connected fragment scored 22.92 / 28.95% on photo 053. Joining neighboring fragments recovered more of this irregular cut. The other two accepted masks did not change. The improvement in the outline therefore rests on one example and joining fragments risks including healthy pixels. We explored several neighborhood sizes, outline widths and calibration rules using these benchmark results. The two seeds share the same photos and do not test generalization to new products.

## Five-product replay
We independently retrained the depression network at both seeds using the loaded source photographs, starting again from component discovery within the regional branch. All 275 breakfast-box rows matched the prototype for predicted, annotated and overlapping pixels. This check reused the incoming detector counts.

We applied the new predictions to the previous per-photo counts, retained the other four collections, and checked the annotated pixel counts for all 1,568 photos. All 15 pooled targets still pass at both seeds. No additional healthy predictions appeared.

| Dice (%) | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical | 89.830 | 89.773 |
| Pooled structural | 87.329 | 86.466 |
| Pooled combined | 89.580 | 89.440 |
| Mean logical per defective photo | 81.002 | 80.957 |
| Mean structural per damaged photo | 66.054 | 65.281 |
| Mean combined per defective photo | 74.499 | 74.137 |

Recomputing pooled Dice from each collection's predicted, annotated and overlapping pixel counts gave the following percentages.

| Product | Logical | Structural | Combined |
|---|---:|---:|---:|
| Juice bottle | 85.925 / 85.976 | 86.182 / 86.070 | 85.961 / 85.989 |
| Breakfast box | 88.265 / 89.391 | 87.992 / 86.716 | 88.202 / 88.761 |
| Screw bag | 92.106 / 91.275 | 85.870 / 85.224 | 91.982 / 91.154 |
| Splicing connectors | 89.650 / 89.656 | 86.845 / 86.640 | 89.500 / 89.494 |
| Pushpins | 91.854 / 91.480 | 85.745 / 85.466 | 91.751 / 91.380 |

A subsequent fresh end-to-end run of `--depression` across all 1,568 photos reproduced the aggregate Dice results above for both seeds, including 920 and 916 overlapping defective photos and zero healthy alarms. This verification covers the depression configuration. Later mixture and texture reviews are separate experiments.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --depression "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--item-vacancy` for the preceding configuration.
