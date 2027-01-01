# Can an inspector learn the outline of an intact package?

The [material detector](SHARED_RESIDUAL_MATERIAL.md) deliberately pays less attention to the seams of a package. This reduces confusion with reflections, but a tear can remove a piece of the very edge the detector ignores. In the development set, the first 16 damaged bag photos show openings and torn edges. Together their annotations cover 33,096 of 148,078 damaged pixels, or 22.35%. This made package damage a useful next problem.

Imagine covering a small part of an intact bag with your hand. Could you draw the missing edge from the visible part? We tried three approaches.

* **Median** uses the typical shape across healthy training photos.
* **Linear** learns twelve common ways the shape varies. It adjusts the outline to fit the visible object, repeatedly reducing the influence of regions that disagree strongly with the prediction.
* **Neural** learns to reconstruct the outline after we add noise and hide a random section of the boundary. It compresses the visible shape into eight numbers and uses them to predict the intact shape.

## What the models see

The same eligibility test ran on the first 96 normal training photos of each product. It requires a nearly uniform exterior and a brighter foreground covering between 10% and 90% of pixels. Only screw bags qualified. No product names or corner coordinates enter the model. The exterior test, model sizes and scoring rules are hand-designed.

The [implementation](normal_parts/shared_silhouette_completion.py) estimates a brightness cutoff from the outer edges of the photos. At each point on a 160 by 110 grid it records the distance to the nearest boundary, positive inside and negative outside. The models estimate variation near the typical boundary. Deep inside, all three use the median prediction.

A gap is a connected group of dark pixels where the model expected foreground. Thick gaps deep inside the predicted outline score higher than thin differences along the edge. For each model the strongest gap across 96 healthy training and 60 healthy validation photos sets the warning limit. We keep all earlier warnings unchanged. On a previously silent photo we return only the strongest gap if it exceeds the limit. A separate comparison adds a four-pixel margin around it at 640 by 440 resolution, equivalent to one grid cell.

## Which outline would we choose from healthy photos?

Hide one disk of radius 48 pixels near the typical boundary in each of the 60 validation photos. Compare the reconstructed foreground with the original thresholded foreground inside the disk. Use identical disk locations for both seeds. These masks approximate the visible package. They are not human annotations.

| Model | Hidden foreground Dice, seeds 42 / 7 |
|---|---:|
| Median | 95.521 / 95.521% |
| Linear | 97.154 / 97.154% |
| Neural | 96.694 / 96.683% |

The validation rule selected the linear model both times. It learns from the same 96 training masks in both runs and has no random initialization. The neural model improved on a fixed outline. It did not win the recovery comparison.

## What happened on real damage?

Each pair shows seeds 42 and 7. A single correct pixel counts as a hit. Mean Dice gives each of the 82 damaged photos equal weight.

| Method | Structural Dice | Physical hits | Mean structural Dice |
|---|---:|---:|---:|
| Previous material model | 36.682 / 38.027% | 23 / 25 | 19.193 / 20.117% |
| Median | 43.774 / 44.882% | 28 / 30 | 23.928 / 24.852% |
| Linear | 46.710 / 47.773% | 33 / 35 | 27.623 / 28.547% |
| Neural | 47.326 / 48.847% | 32 / 35 | 27.518 / 29.308% |
| Median with margin | 44.336 / 45.383% | 28 / 30 | 23.929 / 24.854% |
| Linear with margin | 50.875 / 51.818% | 33 / 35 | 29.397 / 30.322% |
| Neural with margin | 48.977 / 50.951% | 32 / 35 | 28.116 / 30.074% |

Without a margin the neural model had higher pooled structural Dice than the linear model in both runs. With a margin the linear model scored highest. The margin is an engineered comparison motivated by inspecting benchmark failures. Only the choice of shape model used the healthy recovery score.

The linear model with a margin changed the same ten photos in both runs, all previously missed tears. Logical Dice stayed at 90.698 / 89.669% with 116 / 115 hits of 137. Healthy alarms stayed at 1 / 0 of 122. Combined Dice rose from 89.937 / 88.900% to 90.079 / 89.045%.

**49 / 47 damaged photos were still missed entirely.** Their annotated areas fell from 88,287 / 86,167 to 61,995 / 59,875 pixels. Photos 075, 068 and 067 together account for 19,381 of the remaining pixels in either run. They contain faint or overlapping objects. The next question is whether the current detector explains away an unfamiliar object when it overlaps a familiar one.

This standalone study remains below 85% structural Dice. The other four products were inactive and the [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) is unchanged. The results are retrospective and the two seeds share the same photos.

## Reproduction

Run from the repository root. The first command rebuilds the previous predictions and checks the archived material report before saving compressed masks. The second retrains the shape models and verifies the [new report](shared_silhouette_completion_results.txt).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m normal_parts.shared_outline_cache .artifacts/outline.npz "${roots[@]}"
python -B -m normal_parts.shared_silhouette_completion_report verify .artifacts/outline.npz "${roots[@]}"
```

Each score row gives product, seed, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice per damaged photo. Recovery rows give the brightness cutoff, calibrated warning limit and hidden-region Dice. Missed rows count zero-overlap photos and their annotated pixel total, then list the five largest misses. Change rows give the group, zero-based photo index, annotated pixels, previous overlap and predicted area, then new overlap and predicted area.
