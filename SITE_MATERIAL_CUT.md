# Can both materials survive an extreme boundary shift?

The [first boundary experiment](FIVE_PRODUCT_PROGRESS.md#how-far-did-the-material-move) rejected a shift if either side occupied less than half the smallest healthy area. That conflated a narrow surviving material with a missing one.

Run the shared inventory route with `--material-boundary`. Its second column retains the old decision. The final column uses a neural classifier trained on normal training profiles. Each side becomes eight bins of two material probabilities, regardless of width. Negative pairs exchange, duplicate, mix, remove or weaken the sides. The network learns to distinguish these examples from intact pairs. The healthy travel range, axis choice, synthetic changes and area-based matching remain engineered.

Both seeds reproduced all previous pixel counts on 275 breakfast box photos after refitting on cached descriptors. Logical Dice stayed at 87.841 / 88.276%. The other four products still have no qualifying pair. This is a retrospective comparison.

## Controlled width test

For each of 62 healthy validation grids, average the patch probabilities across the paired cell in each row. Split at the maximum cumulative difference between the two class probabilities. Resize the two profiles independently with OpenCV area interpolation to place the first material at 10, 20, 30, 70, 80 or 90 percent of the occupied rows, rounding to the nearest row. Broadcast across columns and supply the smaller side's original region area as the prior. Repeat with the larger side's material on both sides and with the profiles exchanged.

| Proposals to narrow the warning per seed | Former rules | Learned |
|---|---:|---:|
| Intact shifted pair | 248/372 | 372/372 |
| Repeated material | 0/372 | 0/372 |
| Reversed order | 0/372 | 0/372 |

The extra 124 decisions came from the two extreme widths. This measures the decision on synthetic probability grids with a supplied warning. It does not measure end-to-end accuracy on new products. Run `python -m unittest tests.test_site_material_cut` for small synthetic regression cases.
