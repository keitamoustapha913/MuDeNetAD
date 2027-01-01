# Does the chip review work inside the full inspector?

The earlier [chip comparison](CONTEXT_CHIP.md) used saved predictions from the component inspector. This experiment fits the complete [ChipInspector](context_chip_review.py) directly from healthy training and validation images. Each test photograph goes through the inspector once. The model receives an image and requested output dimensions. The evaluation script loads the defect annotation only after computing the prediction and all boundary variants.

The [audit](context_chip_live_audit.py) checks the selected inspection step and the annotated, correctly highlighted and predicted pixel counts on every photograph against the earlier comparison. Matching counts establish agreement on the reported metrics. They do not prove that the masks have identical geometry.

## What is responsible for the remaining error?

We measure two different sources of error. The first is a defect with no correct overlap, including a nonempty prediction in the wrong place. The second is an inaccurate outline on a defect the inspector partly locates. To isolate the first contribution we calculate what the pooled structural Dice would be if every completely missed defect had a perfect prediction while all other masks stayed unchanged. That calculation uses annotations and is only a diagnostic.

We also test whether outlines are consistently too large or small. We erode or dilate each output mask with a three- or five-pixel elliptical kernel at evaluation resolution. In addition to applying each change to all photos, we measure each inspection step separately by changing only masks produced by that step. This uses the selected step from inference, without consulting the defect class. The unmodified mask remains the default.

## Results on 310 pushpin photographs

All 1,240 direct decisions matched the earlier inspection step and pixel counts. Each fit located at least part of all 91 logical defects and left all 138 healthy photographs clear. The four fits reuse the same photographs.

| Training seeds | Physical photos with overlap | Logical Dice | Structural Dice | Mean structural Dice per damaged photo | Combined Dice | Structural Dice if every complete miss were fixed perfectly |
|---|---:|---:|---:|---:|---:|---:|
| 42 and 7 | 71/81 | 93.63% | 73.27% | 65.27% | 93.33% | 77.77% |
| 7 and 42 | 73/81 | 93.61% | 73.35% | 66.19% | 93.31% | 75.57% |
| 13 and 29 | 69/81 | 93.63% | 70.98% | 62.76% | 93.30% | 76.50% |
| 29 and 13 | 68/81 | 93.63% | 70.81% | 62.21% | 93.30% | 77.92% |

All four fits found 67 physical defects and all four missed eight. The other six depended on training initialization. Even perfect recovery of complete misses alone would leave every fit below 78% structural Dice. This separate experiment still falls short of the 85% structural target.

For the first fit, the cell inspection step accounted for 10,388 of 17,079 incorrectly classified pixels on damaged photos. It included 5,243 extra pixels and omitted 5,145 defect pixels. Simply shrinking every outline by one pixel reduced structural Dice from 73.27% to 68.85%. Expanding every outline reduced it to 71.22%. All four fits showed the same direction of change. Expanding just the chip predictions by one pixel gained less than 0.2 percentage points in each fit. These retrospective checks suggest focusing on which pixels belong to damaged parts within each cell. The [five-product comparison](FIVE_PRODUCT_PROGRESS.md) uses a separate hybrid inspector and remains unchanged.

## Reproduction

Run in Bash from the repository root with the vision environment active.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
for pair in "42 7" "7 42" "13 29" "29 13"
do
    read -r primary confirmation <<< "$pair"
    python -B -m context_chip_live "$root" "$primary" "$confirmation" | cmp - "context_chip_live_$primary.txt" || exit 1
done
python -B -m context_chip_live_audit
python -B -m unittest tests.test_chip_live tests.test_context_chip tests.test_complete_cells tests.test_registered_absence tests.test_context_direction tests.test_context_glare tests.test_context_palette_merge tests.test_context_cell_review tests.test_context_palette tests.test_context_cells tests.test_context_completion tests.test_context_bend tests.test_context_pairs tests.test_context_tail tests.test_context_unmix
```
