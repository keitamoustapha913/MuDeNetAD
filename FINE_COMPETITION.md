# Do distant healthy details hide the damage?

We refitted the original [fine detector](FINE_CONTEXT.md) on healthy training data for all five products at seeds 42 and 7. We ran each whole photograph once per fit, then restricted the search on that same score map. This holds the defect, context, model and scores fixed.

We used the annotated location to center a window at least 24 or 48 tiles across, expanding each dimension as needed to contain every defective pixel and clipping to the image. One tile spans three evaluation pixels on industrial photographs. The synthetic exercise works directly on the tile grid. The last search covers the entire image. We never supplied the window to the network. **These searches use privileged information for diagnosis and cannot serve as deployment results.**

Each pair shows seed 42 followed by seed 7. Peak hits count images where the highest scoring tile intersects a marked pixel. Mean Dice uses the best possible raw score threshold per photograph for the specified window. The annotation is identical across the three searches.

| Search window | Peak hits on 432 real defects | Mean Dice on real defects | Peak hits on 261 simulated changes | Mean Dice on simulated changes |
|---|---:|---:|---:|---:|
| 24 tiles or larger | 244 / 229 | 56.35 / 56.21% | 141 / 135 | 55.52 / 55.12% |
| 48 tiles or larger | 189 / 183 | 42.98 / 43.62% | 114 / 104 | 41.72 / 40.52% |
| Entire photo | 101 / 102 | 22.25 / 22.41% | 67 / 61 | 21.20 / 22.55% |

The full-image search lost 143 and 127 real hits compared with the narrowest search. On connectors in seed 42, hits fell from 46 of 85 to one. Distant regions can outrank genuine damage. Local discrimination also needs work, since even the narrow search put the strongest response outside the damage in 188 and 203 photos.

The next comparison scores entire connected regions instead of selecting them solely by their most suspicious tile. This gives a learned classifier access to the region's shape, color deviation and distribution of scores without supplying the location of any real defect.

## Reproduction

The refits reproduced all earlier full-image hit counts and mean best Dice to within 0.00000001 percentage points. The audit checks both seeds and both kinds of targets per product, then weights the results by image count.

```bash
python -B -m fine_competition "${roots[@]}"
python -B -m fine_competition_audit fine_ranking.txt fine_competition.txt
python -B -m unittest tests.test_fine_proposals tests.test_fine_ranking tests.test_fine_context
```
