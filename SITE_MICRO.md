# Can the shared network learn to find tiny stains?

The [finer grid](SITE_FINE.md) recovered only two more defects among 211 physical defects smaller in area than one original grid cell. We tested a shared network trained directly on small synthetic spots. This experiment builds on [normal color support](COLOUR_SUPPORT.md) and keeps all previous nonempty predictions.

## How it learns

We resize each image to 160 by 160 pixels. For each collection, all but the last 96 good training photos supply a color histogram for the whole picture and a separate histogram for each of 64 square regions. For every pixel the network sees two distances to the nearest observed color and two log counts of that color. The global histogram uses 64 bins per channel and regional histograms use 32.

Each remaining good training photo supplies four crops. One is clean, one has a brightness change and two have color changes. Each synthetic ellipse has radii between one and five pixels. A shared convolutional network learns to outline the edits across all five collections. The network receives no product names, defect annotations or component coordinates. The grid, synthetic edits and combination rules are hand-designed.

On a blank prediction, we compare the highest three by three average response to the maximum seen on good validation photos for the same collection. The more conservative version also requires the whole-image color distance map to pass its own three by three check. The two peaks may occur at different locations. We mark neural responses above a quarter of the image peak and resize to the evaluation dimensions. These choices were explored on the development benchmark.

## What changed?

Pairs give seeds 42 and 7. Physical misses count damaged photographs with zero overlap out of 432. Good alarms count flagged photos out of 575.

| Check and outline | Physical Dice (%) | Mean per damaged photo (%) | Physical misses | Good alarms | Misses among 211 small defects | Mean small-defect Dice (%) |
|---|---:|---:|---:|---:|---:|---:|
| Previous shared detector | 27.51 / 29.83 | 11.49 / 12.31 | 336 / 332 | 18 / 20 | 192 / 193 | 3.09 / 3.30 |
| Global color distance | 28.58 / 30.82 | 20.07 / 20.57 | 268 / 267 | 30 / 32 | 149 / 151 | 15.95 / 15.96 |
| Regional color distance | 28.67 / 30.79 | 19.19 / 19.39 | 260 / 261 | 46 / 48 | 146 / 149 | 12.37 / 12.14 |
| Neural alone | 29.51 / 32.33 | 21.20 / 22.97 | 251 / 243 | 38 / 38 | 144 / 148 | 14.20 / 14.47 |
| Both checks, global outline | 28.15 / 30.65 | 18.02 / 19.49 | 292 / 283 | 19 / 22 | 160 / 162 | 13.90 / 14.13 |
| Both checks, neural outline | 28.26 / 30.84 | 17.40 / 19.23 | 288 / 280 | 19 / 22 | 157 / 160 | 11.84 / 12.46 |

With both checks the neural outline recovered 48 / 52 physical misses, including 35 / 33 small defects. The simpler global outline has better mean Dice on small defects at the same alarm rate. The higher neural coverage comes with a loss of outline accuracy. The conservative comparison adds one / two good alarms. It leaves 128 complete logical misses in each run, with pooled logical Dice of 72.84% / 72.82% and combined Dice of 69.25% / 69.48%.

| Product | New physical overlaps with both checks and neural outlines | Additional good alarms |
|---|---:|---:|
| Breakfast boxes | 2 / 5 | 0 / 0 |
| Juice bottles | 4 / 7 | 0 / 0 |
| Pushpins | 24 / 23 | 0 / 0 |
| Screw bags | 10 / 9 | 0 / 1 |
| Splicing connectors | 8 / 8 | 1 / 1 |

The main inspector is unchanged. The results are retrospective. A color-based check has limited evidence for a defect that retains the normal color palette.

## Reproduction

Run `python -m normal_parts.site_micro_check` with the five product directories to refit and count overlap on the original evaluation grids. Run `python -m normal_parts.site_micro_results` to combine these counts with archived earlier predictions. The live `site_micro.inspect` function defaults to the two checks and neural outlines. The evaluation uses the same scoring functions with archived counts for the incoming masks.
