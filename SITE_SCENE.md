# When does the whole photograph need a warning?

The [fixed outline experiment](SITE_SCALE.md) put an upper limit of 32.62% / 35.26% on logical Dice for connectors. At seed 42 the proposed outlines covered only 21.69% of the marked logical pixels before any alarm decisions. Fourteen of 108 logical connector photos have full-frame annotations. These account for 63.00% of all marked logical connector pixels. They include an empty fixture and a different assembly. Seeing these examples informed this experiment.

## Learning the extent of the change

For each product, the last 96 good training photos supply examples of normal views and local edits. To create a large disruption, we either shift the grid by roughly half a frame or tile a small patch across the scene. We pair each disruption with both its original and a locally edited example. No defect masks enter training.

Earlier training photos supply a median grid and the normal variability at each location. For each query we measure appearance changes at the same place, typical patches missing from the entire view and unfamiliar patches appearing anywhere. We summarize how these changes spread across the grid, giving separate measurements for rare and variable regions. A shared neural classifier learns to distinguish global changes from normal photos and local edits. The decision to mark the whole frame requires a positive logit exceeding all good validation logits for the product. Other predictions stay unchanged.

The transfer control omits the evaluated product from classifier training. It still uses that product's normal references, validation photos and original inspector. Neither experiment measures blind generalization.

## Results on 1,568 photographs

Pairs give seeds 42 and 7. Letting the classifier raise new alarms added a false alarm on a good pushpin tray in the second run. We then restricted it to resizing nonempty predictions. This changed only 7 and 9 connector masks, all with full-frame annotations. All other predictions stayed unchanged.

| Measure | Shared selector | Resizing existing warnings |
|---|---:|---:|
| Connector logical Dice | 29.81 / 31.27 | 55.12 / 61.59 |
| All five logical Dice | 65.95 / 66.11 | 69.36 / 70.36 |
| Mean logical Dice per photo | 49.93 / 49.71 | 50.61 / 50.56 |
| Structural Dice | 24.50 / 26.94 | 24.50 / 26.94 |
| Combined Dice | 62.62 / 63.03 | 65.83 / 67.03 |
| Logical misses | 144 / 146 | 144 / 146 |
| Good photos flagged | 16 / 17 | 16 / 17 |

The gain comes entirely from better coverage of large defects. Transfer training recovered only five and zero full-frame connector outlines, leaving pooled logical Dice across all five at 68.43% and 66.11%. This instability and the remaining local misses limit the conclusion. The main inspector is unchanged.

Run `python -m normal_parts.site_scene_check` with the five product directories to regenerate the scores. Run `python -m normal_parts.site_scene_results` to replay the original and restricted decisions. The live `site_scene.inspect` wrapper accepts the selector, trained classifier, normal training and validation grids, and query images. Benchmark counts use archived selector predictions and freshly computed classifier scores.
