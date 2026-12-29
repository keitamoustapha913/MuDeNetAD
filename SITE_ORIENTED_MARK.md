# A thin object among pieces of food

The [moving surface checks](SITE_MOVING_SURFACE.md) missed a long dark object in breakfast box 005. The [stroke network](SITE_STROKE.md) had seen simulated marks but left this photo blank. Dark gaps between pieces of food can look remarkably similar. The direct score on the defect was about 115.3, below the strongest healthy examples in the same region at both seeds.

## What the network sees

Rotate the image in five-degree steps. Within each discovered material, search for a consistently dark line with brighter material on both sides. Retain the strongest location and angle, then rotate the original image so the proposed line runs horizontally through a 96 by 32 crop.

We train a small convolutional network on 768 examples. We add artificial dark strokes to healthy crops at random angles. About 40% of examples are instead unaltered candidate regions from the high-scoring tail of healthy training images, with brightness changes and reflections across the vertical axis. These examples teach the network to reject natural gaps. The inputs are color and position within the aligned crop.

Only an empty prior mask can change. A candidate must reach the 95th percentile of the direct scores for its material. Multiply the direct score by the mean network probability in the central band. Require this product to exceed the largest healthy training or validation value for the material by 25%. Project pixels above 50% probability back to the original photograph.

Without the margin, healthy photo 077 also crossed the limit in both trials. We chose the margin after inspecting that error. The candidate geometry, simulated examples and thresholds are engineered. This experiment provides retrospective evidence on a single recovered real object.

## Simulated marks

We also placed one simulated stroke in each of 62 healthy validation photos using the same positions and angles across seeds. These photos had already contributed to threshold calibration. The standalone check overlapped 44 and 43 marks with mean Dice of 62.54% and 62.80%, including misses. For the nine smallest masks below 300 pixels, only two and one had any overlap. Run `python -m normal_parts.site_oriented_mark_check /path/to/breakfast_box` to repeat the challenge.

## Real-photo replay

We refitted material discovery and the new detector for both seeds, then checked every empty prediction from the [moving surface counts](site_moving_surface_counts.csv). Only photo 005 changed in the [updated counts](site_oriented_mark_counts.csv). Of 283 annotated pixels, 145 of 185 predicted pixels overlapped at seed 42 and 197 of 295 overlapped at seed 7. Dice was 61.97% and 68.17%. Complete structural misses fell to 13 and 15 of 90. Use `--oriented-mark` in the [shared command](SITE_INVENTORY_TOTALS.md#reproduction).
