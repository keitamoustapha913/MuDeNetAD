# Small pits on moving items

The [previous experiment](PART_DISPLACEMENT.md) recovered chipped edges on aligned components. Applying the same displacement training to 96-pixel views of individual breakfast-box items failed to recover any of the remaining misses when either total positive score or highest score had to exceed its maximum on all healthy training and validation crops. Natural changes in appearance are much larger here. Small pits can also resemble the dark recess around a healthy stem.

## Changing the training exercise

We reused the [item discovery and surface model](ITEM_DETAIL.md). The new [indentation exercise](normal_parts/item_indent.py) gives a synthetic dent a rounded depth profile. The texture stretches or contracts around its center. Brightness changes with depth and a randomly chosen lighting direction. We vary the size, elongation, roughness and blur. The model learns to segment the synthetic footprint on otherwise healthy crops.

The two networks use seeds 42 and 7. We average their pixel scores before selecting the strongest local response across the three discovered items. The highest response on healthy validation photographs sets the alarm limit. The earlier depression outline projects the warning into the photo. Invalid frames are skipped and any earlier prediction takes priority. The two five-product replays therefore share one new inspector. Only breakfast boxes met the existing discovery and resolution requirements.

## How stable is the decision?

The [control](normal_parts/item_indent_control.py) compares the networks on 351 healthy training, 62 validation and 102 healthy test photos. It counts scores above the cutoff before any previous predictions are considered.

| Model | Validation maximum | Healthy test maximum | Training scores above cutoff | Healthy test scores above cutoff |
|---|---:|---:|---:|---:|
| 42 | 1.587 | 2.583 | 3 | 2 |
| 7 | 0.067 | −0.136 | 4 | 0 |
| Average | 0.739 | 0.683 | 3 | 0 |

The average cleared the healthy test set by a narrow margin. Removing the highest validation score would lower the cutoff to 0.660 and flag one healthy test photo. Three training photos exceeded the chosen cutoff. A cutoff based on the maximum across both healthy splits would miss all three recoveries. These observations limit the evidence for deployment. Test failures informed the experiment.

| Previously missed photo | Annotated pixels | Predicted pixels | Correct pixels | Dice |
|---|---:|---:|---:|---:|
| 054 | 772 | 581 | 529 | 78.20% |
| 060 | 506 | 246 | 221 | 58.78% |
| 071 | 550 | 229 | 160 | 41.08% |

Model 7 alone also found all three, with Dice of 78.64%, 53.99% and 39.19%. Model 42 alone recovered only 071. Several outlines remain too small. On 071 the detector outlined only one of two visible marks.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.item_indent "${roots[@]}" | cmp - normal_parts_item_indent_results.json
python -m normal_parts.item_indent_results "${roots[@]}"
python -m normal_parts.item_indent_control .artifacts/cross/breakfast_box
python -m unittest tests.test_item_indent
```

The archive contains the validation limits and nonempty proposals. Each row gives annotated, correct and predicted pixel counts after a PNG round trip. The replay uses archived counts for earlier stages and checks annotation areas against the dataset.
