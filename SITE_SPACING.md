# Can the inspector learn when to count parts?

Imagine a tray of pins. If we sort possible pin centers from strongest to weakest, the last real pin should usually stand out from the first background mark. If the pins occupy fixed places, the nearest pin to each place should also stand out from the next nearest pin. A bag of loose parts can have a reliable count without reliable positions.

The [previous selector](SITE_ROUTE.md) required a separation ratio above one, agreement on the count in at least 95% of validation photos and at least 95% of individual centers close to their assigned locations for fixed sites. These hard decisions can change when a few good examples contain weak detections. The shared `discover_route` now learns to compare two distributions and uses the same network for count and location.

## How it learns

We keep the existing gradient search for a promising scale. Every twelfth healthy training photo supplies up to 21 ranked peaks at that scale. For each training example we pick two neighboring ranks and draw 16 photos with replacement. Their two columns of strengths are the negative example. For a positive example we sort the same 32 values together and split them into lower and upper halves. The network practices recognizing the separation. Some original rank pairs are already well separated, so the negative labels are noisy.

The network compares sorted values after removing their shared mean and scale. At inference we use 16 quantiles per column. We evaluate every possible boundary from two through twenty parts. The highest scoring boundary needs a positive logit and the same winning count on the remaining healthy training photos. Otherwise we use the spatial model. The extra count check was added after small validation subsets sometimes suggested a fixed count on bottles.

For an accepted count, we align training detections one to one and take median positions. On validation photos we compare the nearest and second nearest detections to each position. The same network decides whether the distances separate enough to use fixed sites. Otherwise the detector treats the parts as mobile. No product names or annotated defects enter this process.

The peak representation, scale search, matching procedure, three available strategies and downstream checks remain engineered. The network learns the selection decision for each collection. It does not learn a new inspection strategy from scratch.

## Verification

Run the following with the five product directories in the roots array.

```bash
python -m normal_parts.site_spacing_check "${roots[@]}"
python -m unittest tests.test_site_spacing tests.test_site_route tests.test_site_set
```

The check compares route, population parameters and center coordinates with the original selector. It also checks each half of validation separately at seeds 42, 7, 13 and 31. The subset experiment compares only the decision to accept a count and the value of that count. Its reference is the original full-data decision. Repeated draws share photographs, so stability here cannot establish accuracy on new products.

## Results on healthy photos

The live selector reproduced the previous route, scale, count proposal, strength cutoff, separation ratio and center coordinates on all five collections. The decisions also matched for both halves of validation at all four seeds. The table shows how often 50 random subsets of 16 validation photos reproduced the full-data count decision. Ranges cover the four training seeds.

| Collection | Decision | Original | Network alone | With second count check |
|---|---|---:|---:|---:|
| Juice bottle | Spatial | 50 | 35–41 | 50 |
| Breakfast box | Spatial | 50 | 50 | 50 |
| Screw bag | 4 mobile centers | 36 | 50 | 50 |
| Pushpins | 15 fixed sites | 31 | 50 | 50 |
| Splicing connectors | Spatial | 50 | 50 | 50 |

With 32 validation photos the original count decision held in 241 of 250 subsets, and the new one held in 250 at every seed. The new selector receives the same healthy datasets and uses more of the training set for confirmation. Four mobile centers refer to recurring compact parts, excluding elongated objects.

We also dropped the weakest of the expected peaks in a random 10% of validation rows and moved all subsequent peaks up one place. These edits simulate missed detections on healthy products. Across ten draws and four network seeds the learned selector preserved the original output in 30 of 40 bag trials and all 40 tray trials. The previous count agreement rule failed in all ten draws on both products. At 20% corruption only two of 40 bag trials retained the original output. This remains a limitation.

These results measure selector stability. The five-product localization figures still come from the [previous audit](SITE_FLEX.md). We compared the inputs passed to downstream inspection and did not retrain the entire detector for this change.
