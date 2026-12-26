# Can the network find a visible part left out of the inventory?

The [patch density experiment](RESIDUAL_DENSITY.md) connected distant unusual regions and covered healthy space between them. We next trained a segmentation network to predict the unaccounted object directly.

Each good training image supplies an estimated inventory. We project the learned silhouettes of long parts and cover compact parts at their estimated centers. During practice we remove an entry from the inventory mask and leave the photo unchanged. The network sees brightness, local detail and the remaining coverage. Its target is the withheld region. It also sees intact inventories with empty targets. The projection is approximate and can include more than the object.

At inspection we average four rotated predictions, restrict the result to the learned moving region and sum positive scores in each connected region. The strongest region must exceed the maximum observed on 60 normal validation photos with all parts supplied.

## Controls and benchmark

We withheld one predicted region per validation photo in a second pass. At starts 42 and 7 respectively, 58 and 52 of 60 regions exceeded the intact limit. Mean Dice against the automatically generated regions before applying this limit was 89.38% and 86.44%. The same photos supplied the limit and the controls. Both passes used the same inventory model. This checks the exercise, with no independent annotations.

| Rule on the earlier trimmed detector | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Unchanged | 73.27% | 76.80% |
| Only on empty warnings | 73.51% | 76.30% |
| Add overlapping proposals | 72.19% | 76.01% |
| Require half the smaller area in common | 72.75% | 76.01% |
| Replace whenever a proposal qualifies | 67.40% | 73.65% |

On damaged bag 037 the detector proposed 1,988 and 2,044 pixels. Only one and four pixels respectively overlapped the marked defect. A visible body can be evidence for a missing attachment even when the body itself is healthy. This result motivated a separate check of the expected endpoints. We excluded all five combination rules from the main comparison.

Run `python -m normal_parts.withheld_object SEED ROOT CACHE OUTPUT` at 42 and 7 with the [trimmed detector cache](PATCH_DENSITY.md). Group the reports by seed in `normal_parts_withheld_object.json.xz`. Use `python -m normal_parts.withheld_results` and `python -m unittest tests.test_withheld_object` to check the comparison.
