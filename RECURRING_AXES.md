# Finding a grid without a fixed pixel spacing

A tray can lose a row in the detector before any individual part is inspected. The earlier full-resolution grid check selects brightness peaks with prominence at least 15 and distance at least 20 on a 320-pixel working image. Darkening the image weakens the outside wall. Reducing the resolution moves neighboring dividers closer than the minimum spacing. These errors happen even on healthy images.

## Predicting recurring boundaries

The optional [discovery model](recurring_axes.py) fits a small network separately along each image axis. Its inputs are five adjacent color pixels, normalized by the brightness and contrast of the current view. The training target is the average minimum-channel intensity at that position across scan lines and healthy training views. The network gets no coordinates, product identity, counts or anomaly labels. It learns to predict a recurring signal from a local patch.

The model averages these predictions over rows and photos, then repeats the procedure for columns. It ranks peaks by prominence and tests progressively larger sets of peaks. For each set it measures how far the interior peaks deviate from equal spacing between the outer two. Under a uniform random placement model the chance of hitting all the disjoint intervals scales with their relative width raised to the number of interior peaks, times the factorial of that number. This is a ranking heuristic. Peaks in real photos are correlated and the score is not a calibrated probability of a grid.

Both axes must have at least four peaks and reproduce the same count and similar locations on separate healthy validation images. Each split supplies up to 16 evenly sampled views. We refine each boundary with the strongest response in its neighborhood on the full training mean. Equal spacing, the minimum count, the search rule and the preference for bright boundaries are engineered. The network cannot discover an arbitrary layout.

## Controls

Run the following command using the paths in [the inventory setup](LIVE_INVENTORY.md).

```bash
python -B -m recurring_axes_check "${roots[@]}"
```

The check compares the original fixed cutoffs, the spacing heuristic applied directly to mean brightness, and two neural fits. Each transformed condition repeats discovery on transformed normal images. A quarter-size image is one quarter as wide and one quarter as tall. The rotation is a quarter turn counterclockwise. These checks measure layout recovery only. The original view also feeds the learned axes directly to the [gap detector](DIVIDER_PRESENCE.md), bypassing the original grid selection and brightness alarm. The rest of the inspection system still uses the original grid routines.

## Five collections and two starting seeds

The [measurements](recurring_axes_results.txt) report the horizontal coordinates first and vertical coordinates second. Only the pushpin collection produced a grid. The other four collections yielded none for any method under any of the four conditions.

| Tray condition | Original fixed cutoffs | Direct spacing check | Neural 42 and 7 |
|---|---|---|---|
| Original | 6 × 4 | 6 × 4 | 6 × 4 |
| Half brightness | 6 × 3 | 6 × 4 | 6 × 4 |
| Quarter turn | 4 × 6 | 4 × 6 | 4 × 6 |
| Quarter size | No grid | 6 × 4 | 6 × 4 |

Counts include the outer edges. The direct spacing check and both neural fits returned identical positions under each condition. This supports replacing the fixed thresholds. The experiment provides no evidence that the extra neural predictor improved these measurements.

The experimental detector examined all 310 original test trays at both seeds. It outlined gaps on 13 trays. The annotation area, correct area and predicted area matched the previous presence experiment for each photograph, with mean Dice of 84.94% and 84.58% on those 13 trays. This measures the gap detector in isolation on a familiar benchmark. It does not update the five-product Dice scores.

## When a bright streak looks like a divider

Run `python -B -m recurring_glare "${roots[3]}"` for the [streak comparison](recurring_glare_results.txt). A bright patch can dominate an average even if it ends well before the opposite wall. The optional `robust=True` mode uses the 25th percentile across scan lines for both the predicted response and boundary refinement. A strong response must persist across most of the view.

The [probe](recurring_glare.py) fits on 16 healthy trays, then inserts a white streak into the same position in 16 validation trays. It estimates row locations on that stack and compares them with the direct training estimate within two pixels. Each width and length has three placements, one between each consecutive pair of boundaries. These are repeated synthetic conditions on the same images. The probe isolates row estimation and refines on the edited stack. In ordinary discovery only training views refine the final centers.

| Length across tray | Average, direct or neural | Median brightness | Lower quartile, direct or neural |
|---|---:|---:|---:|
| One eighth | 0/6 | 6/6 | 6/6 |
| One quarter | 0/6 | 6/6 | 6/6 |
| Half | 0/6 | 0/6 | 6/6 |
| Full | 0/6 | 0/6 | 0/6 |

Both one- and three-pixel thicknesses gave the same result. Both seeds recovered all 18 partial-streak layouts using the lower quartile. Direct brightness matched the neural predictor. All methods failed on the six full-width streaks. The aggregation change improved this synthetic check. On the full clean collection it shifted the first horizontal boundary from row 12 to 13 in both fits, so the clean gap results above apply only to the default mode.

## Separating a complete streak from a wall

One full-width streak can produce two peaks in the network output because adjacent patches overlap. In one probe the streak produced peaks at 92 and 95, both stronger than the last wall. Discarding just the strongest peak was insufficient.

The optional [clutter check](axis_clutter.py) first tries the original periodic selection. On failure it suppresses competing peaks inside the five-pixel input width, then tries omitting one peak from each candidate set. It restricts refinement to a quarter of the shortest observed interval. Removing a peak risks finding apparent walls in ordinary texture, so `discover(train, valid, seed, clutter=True)` also requires a compatible estimate from the direct brightness profile on both splits.

The [probe](axis_clutter_check.py) uses the same healthy photos and two-pixel tolerance as the earlier streak comparison. Each row describes conditions on the same stack of 16 validation trays. Run `python -B -m axis_clutter_check "${roots[3]}"`. The [counts](axis_clutter_results.txt) give successes and trials. Each neural pair shows seed 42 followed by seed 7.

| Condition | Direct | Omit one peak | Merge nearby peaks then omit one | Also require direct agreement |
|---|---:|---:|---:|---:|
| Partial streaks, 18 | 18 | 18 / 18 | 18 / 18 | 18 / 18 |
| Full streaks at midpoint, 6 | 6 | 0 / 3 | 6 / 6 | 6 / 6 |
| Full streaks at one or two thirds, 6 | 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| Full streaks with five-pixel circular shift, 6 | 4 | 0 / 0 | 6 / 3 | 4 / 2 |
| Correctly declined after one wall erased, 4 | 4 | 4 / 4 | 2 / 1 | 4 / 4 |

The earlier lower-quartile rule recovered none of the six midpoint streaks. The new direct and confirmed methods recovered all six. Confirmation prevented false layouts on the four erased views but lost some shifted layouts. These synthetic probes influenced the design. Direct brightness alone remains competitive. This option is separate from the live tray measurement.
