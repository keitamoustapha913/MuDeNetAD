# Can one outline network transfer between products?

The existing second-surface detector estimates a rough region, then uses a color threshold to follow the object. This experiment replaces only the outline step. The upstream detector still learns from good images of each target product. Excluding a category from the outline training does not test transfer of the entire detector.

We simulated curved strands and shaded solid objects on two 96-pixel square crops from every fourth normal training photo. A randomly shifted ellipse supplies an imperfect starting region. A small neural classifier learns to separate the inserted pixels from their surroundings using color differences, local texture and the starting region. No real defect masks enter training. The same simulated samples are used for both initializations.

## Mean Dice on 156 synthetic validation objects

| Method | Run A | Run B |
|---|---:|---:|
| Starting region | 31.68% | 31.68% |
| Existing color rule | 56.30% | 56.30% |
| Trained on all products | 73.26% | 71.61% |
| Trained on the other four products | 66.06% | 65.02% |

These are two crops per sampled validation photo, with shared backgrounds and a shared simulator. The held-out average improved, although breakfast boxes fell from 61.69% to 60.42% in run A.

## Real proposals

We regenerated all 119 and 102 regions above the upstream normal mass limit. The replay checks proposal scores, areas and overlaps. Only two passed the existing alarm policy in each run, both on breakfast boxes.

| Selected object | Color A / B | Shared network A / B | Without breakfast training A / B |
|---|---:|---:|---:|
| Solid object | 96.99 / 97.04 | 97.54 / 97.48 | 97.60 / 98.01 |
| Coil | 87.33 / 88.07 | 54.27 / 53.58 | 51.39 / 54.77 |

Across all 52 and 54 structural proposals before the alarm policy, mean Dice was 23.11% and 24.80% for color and 21.66% and 23.78% for the shared network. Expanding neural outlines by one pixel reached 23.61% and 25.80%. On good photos the network returned nonempty regions for 10/10 and 7/8 candidates versus 6/10 and 5/8 for color. These are conditional comparisons, not full detector scores. This first version was rejected. Development used benchmark feedback.

## Reproduce

Run from the repository root in the vision environment with one CPU thread. Keep the root ordering below because sampling streams depend on sorted path order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
folder=$(mktemp -d)
python -m normal_parts.contour_transfer_masks "$folder" "${roots[@]}"
python -m normal_parts.contour_transfer_check "$folder" "${roots[@]}"
python -m normal_parts.contour_transfer_check --bridge "$folder" "${roots[@]}"
python -m normal_parts.contour_transfer_results
python -m unittest tests.test_contour_transfer
```

The last two commands work directly from the saved pixel counts.

## Reconnecting the coil

The rough region covered 248 and 282 of the 773 marked coil pixels. Before selecting a connected region, the classifier recognized 563 and 545 marked pixels among many background responses. Selecting a single fragment retained only 289 and 284. The corrected step allows weaker responses above a logit of −2 within two pixels of a positive response. Only positive responses inside the rough region vote for the winning connected component. This is an engineered connectivity rule chosen after examining benchmark failures.

| Object | Original color A / B | Reconnected neural A / B | Reconnected without box training A / B |
|---|---:|---:|---:|
| Solid object | 96.99 / 97.04 | 97.41 / 97.60 | 69.02 / 86.16 |
| Coil | 87.33 / 88.07 | 91.53 / 90.56 | 54.50 / 70.08 |

The shared network with reconnection reached 24.82% and 27.40% mean Dice across all structural proposals. Its synthetic score fell to 69.69% and 69.04%. Adding a pixel of padding improved the wider proposal average but hurt both selected objects. The five-product audit uses the unpadded shared model on the existing selected regions. Pass the fitted shared model as `contour_net` to `cohort_outline.predict` to use this path. Omitting it reproduces the older color comparison.

Only two previously detected defects changed per run. Mean structural Dice on boxes rose from 50.81% to 50.86% and from 48.51% to 48.54%. No additional defects were found. The four-product control failed to preserve the gains on these objects, so the results do not establish reliable transfer to unseen categories.
