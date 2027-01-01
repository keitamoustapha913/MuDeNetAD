# Can the surrounding surface distinguish a cut from a normal mark?

Seven damaged breakfast boxes received empty masks from both starting inspectors. A fixed pixel can show different objects between photographs. We first [learn the surface](SITE_EXPOSURE.md) from good photographs and [locate moving components](normal_parts/site_interior.py). We then test whether the color inside each patch is unusual for its immediate surroundings.

The [experiment](surface_neighbors.py) normalizes each component to 96 by 96 pixels. It compares a square of width 3, 7 or 11 to a surrounding square ring. For width w the ring has outer width 4w + 1 and inner width 2w + 1. We measure Mahalanobis distance with a diagonal variance floor of nine. This discounts color changes along directions that already vary in the neighborhood. Each width supplies up to eight local maxima per photograph. The largest score in normal validation defines its alarm limit.

## What failed?

Both neural surface fits selected breakfast boxes. Each of the six missed photos 049, 055, 063, 066, 069 and 074 had a peak inside the damage at one or more scales. Photo 009 showed a foreign object outside the inspected fruit. No correct peak ranked first or passed the corresponding limit. The smallest width triggered on two of the 102 healthy boxes.

| Patch width | Photos with a peak inside damage | Highest such score | Normal validation limit |
|---|---:|---:|---:|
| 3 | 5/7 | 4.51 | 18.07 |
| 7 | 5/7 | 4.13 | 18.54 |
| 11 | 4/7 | 2.76 | 19.99 |

A global threshold on this score cannot recover these defects while keeping every normal validation photo clear. The peaks provide positions only. They do not measure outline accuracy. The inspection pipeline remains unchanged.

Use the [ordered product roots](LIVE_INVENTORY.md) to reproduce the [measurements](surface_neighbors_results.txt). Each row lists the product, seed and either no qualifying surface or the limits, healthy alarm counts and first matching peak for each defect. Peak records give rank, score and whether the score passed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m surface_neighbors "${roots[1]}" "${roots[0]}" "${roots[@]:2}" | cmp - surface_neighbors_results.txt
python -B -m unittest tests.test_surface_neighbors
```
