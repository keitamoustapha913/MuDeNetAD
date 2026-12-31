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
