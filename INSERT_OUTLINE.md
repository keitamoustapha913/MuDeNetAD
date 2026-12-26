# Outlining unfamiliar surfaces

After the end checks, the remaining pushpin errors were mostly imprecise boundaries. Some foreign objects have texture that the color checks miss. Others have an unfamiliar color but an ordinary shape. We tested two ways to recover missing pixels.

* **Synthetic surfaces.** We placed randomly shaded, textured regions on normal training crops. Their masks were known from construction. A small convolutional network learned to draw their boundaries. We calibrated the highest acceptable local response on good validation photos.
* **Directional matching.** A color warning can cover the body of an unfamiliar pin while omitting its point. We rotated the normal outline to match the colored region. Bright detail along the expected extension helps choose between two opposite orientations.

For the combined check, we first use the color match when it fits the learned shape. Otherwise we use the network prediction and check if a familiar shape would explain it. With no proposal we keep the earlier detector. The match thresholds, rotation steps and priority order are design choices. We examined multiple settings on this benchmark.

## Independent experiments

| Prediction used in replay | Seed 42 structural Dice | Seed 7 structural Dice |
|---|---:|---:|
| Previous detector | 81.81% | 80.70% |
| Synthetic surfaces alone | 81.93% | 81.39% |
| Color shape with finer rotation steps and wider outline | 82.09% | 80.93% |
| Color shape with extension evidence | 82.27% | 81.34% |
| Both, network prediction first | 83.28% | 82.78% |
| Both, color match first | 83.38% | 82.81% |

The combined fit reproduced the individual network and color corrections from separate training runs at both seeds. The selected combination improved overlap without recovering the last missed object at seed 7. Mean structural Dice per damaged photo reached 78.93% and 77.58%. These results were obtained after investigating benchmark errors and do not measure performance on new products.

## How to reproduce the comparison

Use one existing output directory per stage. Repeat each command with seed 7. ROOT contains the pushpin dataset.

```sh
python -m normal_parts.textured_insert 42 ROOT NETWORK_DIR
python -m normal_parts.component_completion_check 42 ROOT COLOR_DIR --stage extension
python -m normal_parts.component_completion_check 42 ROOT JOINT_DIR --stage outline
python -m normal_parts.repeated_inspector_check 42 ROOT LIVE_DIR --outlines
```

Run `python -m normal_parts.outline_results` to compare the archived stages. Each archive groups two per-seed JSON reports under the corresponding seed keys. Only evaluation reads defect masks.

## Integrated verification

Both full refits matched the route and three per-image pixel counts across 620 evaluations. Run `python -m normal_parts.outline_progress` to compare them with the independent stage predictions. The pooled structural gains were 1.57 and 2.11 percentage points. Paired resampling of 5,000 sets of photographs gave 95% intervals of +0.41 to +2.83 and +0.71 to +3.57 points. The end checks and other verified stages remained fixed.
