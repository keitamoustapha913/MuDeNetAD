# Can healthy examples set the surface alarm limit?

A strong response on a healthy product tells us that some apparently unusual features can still be normal. The previous [local feature check](SHARED_SURFACE_TRANSFER.md#what-does-the-network-know-before-its-final-decision) added 25% to the broad-window limit after we saw benchmark errors. This experiment asks whether observed healthy responses can replace that number.

## Which photos teach each stage?

The same two shared neural networks inspect every product. For each category, the [reference code](normal_parts/edge_reference.py) sorts the normal training photos by filename and assigns every fifth photo to a local model. This model learns which combinations of the network's 64 features occur in each part of an image. It uses no test images.

The remaining training photos supplied the original network with patches for learning to recognize synthetic surface changes. We now also measure the strongest response on each of these whole healthy photos. They are separate from the local model fit, but the neural network has seen parts of them. Only the validation photos were held out of both fits.

| Product | Local model | Classifier training | Validation |
|---|---:|---:|---:|
| Juice bottle | 67 | 268 | 54 |
| Breakfast box | 71 | 280 | 62 |
| Screw bag | 72 | 288 | 60 |
| Pushpins | 75 | 297 | 69 |
| Splicing connectors | 72 | 288 | 60 |
| Total | 357 | 1,421 | 305 |

## What changes in each comparison?

The small window averages a 3 by 3 neighborhood and the broad window averages a 9 by 9 neighborhood. Each model compares the strongest response at each scale to its own limit. Both windows must exceed their respective limits. We compare these choices using the same feature maps and the same wide outlines.

| Name in the report | How to set the limits |
|---|---|
| previous | Keep the incoming prediction, including the earlier adjusted surface search |
| fixed | Use validation maxima and add 25% at the broad scale |
| validation | Use the two validation maxima directly |
| outer_fence | Also require the broad score to exceed the upper quartile plus three times the interquartile range of healthy validation peaks |
| broad | Include the additional training photos when estimating the broad maximum |
| both | Include the additional training photos when estimating both maxima |
| broad_fence | Take the higher of the broad maximum across both sets and the validation outer fence, retaining the small validation maximum |

We examine each network separately and then require agreement. Agreement means both networks flag the same photo. They can draw different outlines. The supplemental check preserves every nonempty earlier prediction.

## What changed?

The added healthy examples raised the broad limit for connectors by about 27% in each model. For pushpins the extra photos alone left a false alarm on tray 044. The validation outer fence caught that case but by itself left an alarm on connector 107. Using both reference maxima at both scales removed these alarms and lost one recovered breakfast box. Normal box detail sometimes produces a stronger small-window response than real damage.

We combined the broad maximum with the validation outer fence after observing these trade-offs. The table shows photo counts with both networks required to agree. A hit means at least one defective pixel overlapped the prediction. Pairs use the outlines from seeds 42 and 7.

| Limit rule | Healthy alarms out of 575 | Structural hits by this check alone | Structural hits after earlier stages |
|---|---:|---:|---:|
| Fixed 25% margin | 0 | 22 | 369 / 370 |
| Validation maximum | 3 | 24 | 369 / 370 |
| Validation outer fence | 1 | 24 | 369 / 370 |
| Extra photos for the broad maximum | 1 | 23 | 369 / 370 |
| Extra photos for both maxima | 0 | 15 | 368 / 369 |
| Broad maximum and validation outer fence | 0 | 23 | 369 / 370 |

The combined rule adjusted the broad validation maximum by 0 / 0% on bottles, 10.39 / 0% on boxes, 78.56 / 59.78% on bags, 24.60 / 6.16% on pushpins and 26.84 / 26.73% on connectors. Without network agreement this rule still flagged 1 / 2 healthy products.

In isolation this check located three additional defects, pushpin tray 062 and logical bottle cases 065 and 070. Its standalone combined coverage rose from 91 to 94 of 993 defective photos. All three already had earlier predictions. The full sequence matched the fixed rule's overlap and predicted area for every photo in each run, including both recovered breakfast boxes. All 15 pooled targets still passed. For the live option use `normal_parts.edge_embedding.learn_all(roots, seed, healthy_limits=True)`. The original default stays available.

The experiment reused the shared network weights and recomputed healthy responses. We separately refitted local distributions and rechecked 24 photos including healthy candidates and previously blank structural candidates. The saved pixel counts matched for all 31 candidate outline pairs across the two seeds. Peak differences were below 0.00036. The wider evaluation uses earlier saved counts. We did not refit the complete detector.

The numerical limits now come from healthy photos. The window sizes, three-interquartile-range fence and agreement rule are engineered. We used benchmark outcomes to select this combination, so this is still a retrospective comparison. A new product might have an unusually broad healthy distribution, or a single extreme training photo might suppress genuine damage.

## Reproduction

The [recount](normal_parts/edge_reference_results.py) checks that the [healthy peak archive](normal_parts_edge_reference_results.json) covers the expected files and compares regenerated validation maxima with the original limits. The [earlier archive](normal_parts_edge_embedding_results.json) contains every candidate above the original broad validation maximum that could produce an outline. No tested policy lowers that maximum. The replay keeps the original limit as a floor when floating-point values differ slightly.

Run in the vision environment with this root order. The first command after setting the roots prints the comparisons. Each line contains the outline seed, whether a single network decides, whether the check runs alone, and the measurements. The second command refits the networks and prints the reference data.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.edge_reference_results "${roots[@]}"
python -B -m normal_parts.edge_reference "${roots[@]}"
python -B -m unittest tests.test_edge_reference tests.test_edge_embedding tests.test_edge_search tests.test_shared_edges tests.test_surface_coherence tests.test_change_regions
```
