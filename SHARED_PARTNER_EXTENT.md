# What if both connector housings agree with each other?

A wire can connect two identical housings and still be the wrong wire for that pair. The earlier inspector already flagged this mismatch. On 12 photos the warning covered the wire but placed much of the remaining outline too far toward the middle. These were large errors even though every photo counted as a detection.

## Learning the expected size

The [review](normal_parts/shared_partner_extent.py) uses the same procedure on all five products. Only connectors passed the existing paired support and attachment checks. On the first 96 healthy training photos, a small neural network predicts the average housing height relative to its width from the median color of the visible link. It receives no color names or specified housing sizes. The maximum absolute prediction error on healthy training and validation photos sets the tolerance for a mismatch.

On healthy validation photos the network's mean height error was 3.04 and 3.29 pixels in the two runs. Always predicting the median training height missed by 31.05 pixels. Taking the median height of the five closest training colors did even better than the network at 1.66 pixels. Color carries useful information here. The comparison gives no reason to credit neural prediction alone for the improvement.

## Drawing the warning

The review looks for two supports of similar height with a single visible link of familiar thickness and sufficient span. The existing warning must cover most of that link. The review uses the measured orientation of each support to draw along its own edges.

Imagine a housing is too short. Its top could be correct and its bottom could need extending, or the bottom could be correct and the top could need extending. We mark the union of those possibilities. When the housing is too tall, the occupied opening limits how far each end can shrink. We estimate the minimum clearance around the opening from healthy examples and allow one link thickness of uncertainty at the inner boundary.

This rule can misinterpret a discolored wire as evidence of incompatible housings. In an early replay, structural photos 070 and 071 fell from 86.71% and 86.24% Dice to 13.88% and 22.23% in the first run. We now require the original warning on each side of the link to cover at least the area of one strip as wide as a support and as deep as the link is thick. The report retains the unguarded comparison.

## Results on the same 108 logical connector photos

Each pair shows seeds 42 and 7. The main result uses the neural prediction to test the research goal of learning component relationships. The nearest-color control is marginally stronger in both runs.

| Outline | Mean logical Dice per photo | Pooled logical Dice |
|---|---:|---:|
| Previous | 82.682 / 82.679% | 92.495 / 92.504% |
| Change both ends equally | 83.975 / 83.964% | 93.210 / 93.221% |
| Allow either end to change | 85.764 / 85.753% | 93.988 / 93.995% |
| Protect the opening and allow boundary uncertainty | 87.225 / 87.201% | 94.752 / 94.751% |
| Same geometry with nearest colors | 87.273 / 87.271% | 94.756 / 94.768% |

The guarded neural review improved logical photos 071 through 082. The other 1,556 predictions stayed unchanged in each run. Pooled combined connector Dice rose to 94.407 / 94.416%. The study improved outlines on existing detections. It recovered no new defects.

The geometric alternatives and safeguards are hand-designed. Inspecting benchmark errors informed those choices. Both seeds use the same test set, so a blind evaluation is still needed.

## Reproduce the comparison

Run from the repository root with the project dependencies installed. The [report script](normal_parts/shared_partner_extent_report.py) starts from archived masks and reruns the alignment, component and material reviews before this experiment. It fits the new models on healthy data and reads test annotations for scoring. Compare with the [saved output](shared_partner_extent.txt).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_partner_extent_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
```
