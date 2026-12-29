# Can a damage detector learn from four products and inspect a fifth?

The [inventory model](SITE_INVENTORY_TOTALS.md) uses several specialized checks. We tried to replace some of that engineering with a common neural rule. Each of five experiments holds out one collection from network training. The detector still gets healthy reference and calibration photos from that collection. This tests transfer of the scoring rule. It does not test inspection without examples of the new product.

## How the experiment works

We reduce the longer image dimension to 320 pixels. For each collection, all except the final 48 alphabetically sorted healthy training photos set normal ranges for brightness, two color differences and texture at two scales. Each pixel has its own minimum, maximum and standard deviation. Excess is distance outside that range divided by the standard deviation plus two.

On the other four products we draw one translucent ellipse on each of the 48 reserved photos per collection. A neural network learns to distinguish pixels inside those ellipses from ordinary pixels and from unusually strong healthy responses. It sees the eight excesses, eight measures of normal variation and three neighborhood averages of the strongest excess, all log transformed. The synthetic training masks are approximate because the ellipse edges are blurred. A direct control uses the log of one plus the three by three mean of the largest excess. We also smooth the network output over three by three pixels.

For each method we set a separate alarm level at the largest response on any healthy validation image of the target product. Every pixel exceeding it is flagged. We resize the scores by nearest neighbor to the same 640-pixel long edge as the inventory evaluation. No other inventory predictions contribute to these masks. The report checks all 575 healthy and 432 structurally defective photos against archived image identifiers and annotation areas. Healthy false positives count against pooled structural Dice. The mean weights each damaged photo equally, including complete misses.

## Where the signal disappears

Before applying an alarm threshold, we asked whether the highest scoring pixel fell inside a human outline. Ties use the first pixel in row order. The arrows below show how many of these correct peaks remain above the healthy maximum.

| Product | Direct | Network 42 | Network 7 |
|---|---:|---:|---:|
| Juice bottle | 53 → 22 | 39 → 14 | 39 → 13 |
| Breakfast box | 35 → 5 | 32 → 5 | 33 → 5 |
| Screw bag | 17 → 5 | 9 → 3 | 14 → 4 |
| Pushpins | 5 → 0 | 2 → 0 | 2 → 0 |
| Splicing connectors | 26 → 2 | 19 → 2 | 18 → 1 |
| **Total** | **136 → 34** | **101 → 24** | **106 → 23** |

Two limitations are visible. The healthy maximum rejects many correct peaks. Even before setting that threshold the network ranks damage first less frequently than the direct control on every collection. On pushpins only two of 81 damaged photos have a correct neural peak at either seed. Lowering a threshold cannot move a peak to the correct place.

## Reproduction

Run from the repository root with the vision environment active. Use the same ordered collection paths for each fit. The report expects the five dataset directory names used by the inventory audit.

```bash
set -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_pooled_patch_check \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/splicing_connectors .artifacts/five/pushpins \
  | python -m normal_parts.site_pooled_patch_report
```

The two seeds change both generated marks and network initialization. Training excludes the target by resolved root path. The checker rejects repeated roots. The original benchmarks have influenced research decisions throughout this project, so these results remain retrospective.

## First pixel comparison

A photo can have some correct pixels even when its highest scoring pixel lies elsewhere. Here overlap means at least one correct pixel in the thresholded mask.

| Scorer | Healthy alarms out of 575 | Overlap out of 432 | Pooled structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|
| Direct | 10 | 34 | 2.067% | 2.858% |
| Neural 42 | 7 | 30 | 2.148% | 1.935% |
| Neural 7 | 8 | 28 | 1.655% | 1.892% |

Neither neural run touched any structural defect completely missed by the corresponding inventory run. The neural rule did increase screw bag pooled Dice from 1.455% to 11.671% and 9.736%, but this gain did not hold across collections. The shared inventory model and all reported main results remain unchanged.

## Controls

Add one flag at a time to the checker before the pipe.

- `--local` estimates a separate mean and standard deviation of each score at each location using the target's 48 reserved healthy training photos and nine by nine neighborhoods. We divide the centered score by its estimated deviation plus the larger of 0.05 and the spatial median deviation for that method.
- `--support 9` averages scores over nine by nine pixels before calibration and inspection. This tests whether neighboring evidence provides a more stable signal than a single peak.
- `--synthetic` replaces real defects with one fresh artificial ellipse per healthy test photo. Run this without piping to the report. It prints the fraction of peaks inside the ellipse, the fraction inside and above threshold, and the mean Dice in percent at 320 pixels. The three rows give the direct control and networks 42 and 7. The mark generator restarts at seed 123 for each product.
