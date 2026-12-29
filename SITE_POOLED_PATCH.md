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

## Can spatial calibration or neighboring evidence rescue the network?

| Version | Healthy alarms | Structural photos with overlap | Pooled Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Local direct | 6 | 32 | 1.272% | 1.944% |
| Local neural 42 | 9 | 33 | 2.337% | 1.932% |
| Local neural 7 | 5 | 30 | 1.205% | 1.498% |
| Neighborhood direct | 6 | 41 | 3.605% | 4.168% |
| Neighborhood neural 42 | 7 | 31 | 2.930% | 2.429% |
| Neighborhood neural 7 | 7 | 29 | 2.019% | 2.085% |

Local standardization reduced mean Dice at both seeds. Averaging over a neighborhood improved both neural means and both pooled scores, but the simpler control gained more. Neither neural variation overlapped a prior complete miss. None of the three methods found any of the 81 damaged pin trays in either spatial experiment.

## Does success on the synthetic task explain real damage?

| Scorer | Synthetic peak inside | Synthetic peak inside and above limit | Synthetic mean Dice | Real mean Dice |
|---|---:|---:|---:|---:|
| Direct | 435/575 | 249/575 | 28.25% | 2.86% |
| Neural 42 | 375/575 | 268/575 | 25.97% | 1.94% |
| Neural 7 | 384/575 | 270/575 | 28.14% | 1.89% |

On pushpins the two networks signaled correctly on 34 and 42 of 138 artificial marks but neither thresholded map touched real damage. The synthetic and real masks have different locations, sizes, appearances and evaluation resolutions, so the gap cannot be assigned to any one of these causes. Artificial colored marks alone are a poor proxy for real damage in this experiment.

## Matching the unchanged pixels

The original sampler draws half the healthy negatives from the largest excesses. The positives come from randomly placed ellipses. This gives the model an opportunity to use the normal variation at a location to infer whether it was sampled as a positive. The `--paired` control uses the same positive pixels and replaces every negative with the corresponding pixel of the original photo. The eight normal scale features now have exactly the same distribution in both classes. This change also removes hard negative mining, so a change in performance cannot isolate the effect of spatial matching alone.

| Training | Healthy alarms | Structural photos with overlap | Pooled Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Original 42 | 7 | 30 | 2.148% | 1.935% |
| Paired 42 | 11 | 40 | 3.155% | 3.882% |
| Original 7 | 8 | 28 | 1.655% | 1.892% |
| Paired 7 | 13 | 36 | 3.091% | 3.622% |

Matching the negative pixels improved both Dice measures and the number of damaged photos with overlap at both seeds. It also raised false alarms. Eight and ten healthy bags triggered, up from two and three. The new network overlapped bottle 009 at seed 42, where the inventory detector returned an empty mask. At seed 7 the inventory detector already found this mark. There were no other overlaps with prior complete misses. Applying the new network whenever the inventory detector stays silent would risk additional false alarms. We have kept it separate.

The direct neighborhood control still achieved higher mean Dice than either paired network. An improvement over the original sampler does not establish that the learned method is preferable to the simpler rule.

## Why did healthy bags trigger?

The paired detector raised eight and ten healthy bag alarms. The highest scoring location in six and eight of those photos respectively had a combination of red minus green and blue minus green already seen somewhere in the normal training reference. Only one and two of the eleven correctly signaled bag peaks had this property. On bottles the same cue would reject 22 of 23 and 20 of 20 correct peaks. It cannot safely veto warnings across products.

We compared two changes. Use these flags with the reproduction command above.

- `--hard-pairs` keeps half the ordinary matched pairs. For the other half it places another artificial ellipse at one of the 128 strongest healthy responses, chosen uniformly. Within the ellipse it draws 128 matched pixels with replacement from up to 32 high-response locations. A separate random stream preserves the retained examples.
- `--paired --palette` supplies the log of one plus the Euclidean distance to the nearest observed color difference pair in the collection. We average the image over three by three pixels before computing the two signed differences and learn the table on the same reference split as the local ranges. The direct control averages this log distance over three by three pixels. Adding `--mask-palette` zeros the extra network input throughout training and evaluation. Both fits use identical initial weights and training draws. The direct control keeps access to the distance.

| Input or sampling change | Healthy alarms | Structural overlap | Pooled Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Hard pairs 42 | 4 | 28 | 2.059% | 2.003% |
| Hard pairs 7 | 7 | 27 | 2.080% | 1.941% |
| Masked palette 42 | 14 | 43 | 2.993% | 3.587% |
| Palette 42 | 11 | 59 | 4.070% | 4.852% |
| Masked palette 7 | 13 | 37 | 2.641% | 3.292% |
| Palette 7 | 13 | 41 | 2.928% | 3.598% |
| Direct palette | 15 | 79 | 3.573% | 8.670% |

Hard pairs reduced bag alarms to two and three but lost many correct warnings on other products. Against its matched control, the palette improved both Dice measures and reduced or preserved total false alarms. Bag alarms fell from eight to five and eleven to ten. However, the network missed all 81 damaged pin trays even though direct color distance overlapped 24. Neither palette network overlapped bottle 009 at seed 42, which its masked control found.

Across the union of the two inventory runs there were 25 distinct completely missed structural photos. The direct palette score was zero throughout the annotation in 22. In the other three the strongest annotated response was still below the healthy alarm level. The same color may be normal in a different material or region of a product. These results motivated testing the relationship between the center and its surroundings.

## Is that color normal in these surroundings?

A dark mark can be normal on a label and unusual on the bottle beside it. We changed one input to the network. The reference now groups neighborhoods by their average color before estimating which center colors are familiar.

The [neighborhood code](normal_parts/site_surround_palette.py) averages an eleven by eleven square excluding the center three by three. We reduce each channel to 32 levels and cluster samples taken every twelve pixels on the reference images. K-means uses up to 32 centers and a fixed initialization seed of 42 for both network seeds. At every location the nearest code selects one table of observed center color differences. No component coordinates, product identity or defect examples enter this grouping. The number of groups and window sizes are design choices. A color group need not correspond to a physical component.

Use `--paired --surround` in the reproduction command. Adding `--relative` subtracts the log distance to the product-wide palette from the neighborhood log distance. This discounts colors that would look unfamiliar anywhere. Network width, paired edits and initialization match the earlier 20-input palette controls.

| Reference | Healthy alarms | Structural overlap | Pooled Dice | Mean Dice |
|---|---:|---:|---:|---:|
| Product-wide direct | 15 | 79 | 3.573% | 8.670% |
| Neighborhood direct | 31 | 131 | 7.060% | 11.452% |
| Relative direct | 20 | 94 | 4.510% | 4.794% |
| Product-wide neural 42 | 11 | 59 | 4.070% | 4.852% |
| Neighborhood neural 42 | 10 | 101 | 6.414% | 7.634% |
| Relative neural 42 | 9 | 103 | 6.259% | 7.176% |
| Product-wide neural 7 | 13 | 41 | 2.928% | 3.598% |
| Neighborhood neural 7 | 11 | 48 | 3.307% | 4.133% |
| Relative neural 7 | 10 | 50 | 3.133% | 4.011% |

Conditioning on surroundings improved both neural Dice measures and reduced healthy alarms at both seeds. The direct neighborhood score still produced better mean Dice but raised 26 warnings on healthy trays. Neither neighborhood network overlapped any damaged pushpin tray. The large difference between training starts also limits confidence. These low standalone scores are separate from the inventory benchmark.
