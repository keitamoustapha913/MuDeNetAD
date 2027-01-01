# Does averaging hide signs of damage?

The [regional audit](SHARED_FIELD_REGIONS.md) showed that many damaged photos lacked an overlapping candidate on the first pass. For connectors this happened on 56 / 57 of the 85 damaged photos. We investigated what happens before the detector picks a region.

Imagine checking 40 measurements on one patch. If just one is five standard deviations from normal and the others match perfectly, the largest squared deviation is 25. The average is only 0.625. Changing the sign of a deviation leaves both scores unchanged. A learned model can also ask whether the direction of the color change makes sense given the texture.

## Controlled comparison

The [experiment](normal_parts/shared_field_channels.py) uses the same algorithm on all five collections. It trains separate models with the first 96 healthy training images per collection, for seeds 42 and 7. All four scores use the same 40 measurements of color, contrast and fine texture and the same [regional checks](SHARED_FIELD_REGIONS.md). Each score has its own limits calibrated from healthy validation images. Product names and anomaly annotations are excluded from training and scoring.

* **Mean** averages the squared deviations from the expected appearance at each location, divided by the expected variances. This is the archived baseline.
* **Peak** takes the largest of the same 40 squared and scaled deviations. This isolates the effect of averaging.
* **Spatial** retains the sign of each deviation and divides by the expected standard deviation. A network learns which deviations normally appear together.
* **Appearance** trains the same network on the original measurements. It ignores coordinates when scoring a patch. Its later regional calibration still uses location.

Both networks see examples made by exchanging groups of measurements between healthy patches. The task is to tell intact measurements from mixed ones. The network produces a score for incompatibility. Its output is transformed with softplus to keep scores nonnegative for the regional checks. These are local feature relationships. The experiment does not establish that the models understand complete objects or their counts.

Each method can issue a warning from the original score, the score relative to the local healthy maximum, or a logarithmic comparison with normal variation. We also compare sequences that preserve a warning once issued. Extra methods only inspect photos left silent by earlier methods. The ordering is hand-designed and can increase false alarms.

## Did the initial candidates improve?

Each pair shows seeds 42 and 7. A candidate counts if even one of its pixels touches the true defect. Candidate counts use all connected regions on the first pass, before choosing a winner. Final hits use the chosen region after all three regional checks.

| Score used alone | Initial damage candidates touching truth, of 432 photos | Final physical hits | Final logical hits of 561 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|
| Mean | 252 / 247 | 27 / 28 | 131 / 131 | 4 / 4 |
| Peak | 272 / 277 | 36 / 38 | 119 / 122 | 6 / 5 |
| Spatial | 248 / 246 | 81 / 71 | 97 / 115 | 26 / 24 |
| Appearance | 305 / 280 | 89 / 92 | 89 / 93 | 55 / 41 |

Peak improved physical coverage but lost logical hits. Its candidates also covered more area overall. The largest response alone did not solve the problem. Spatial started with about as many overlapping candidate photos as mean and produced many more final hits. The networks also issued more healthy warnings. These comparisons do not isolate ranking from threshold effects.

Splicing connectors illustrate the difference. Mean produced an overlapping candidate on 29 / 28 of 85 damaged photos. Peak reached 35 / 35. Neither issued a correct final warning on those photos. Appearance produced overlapping candidates on 64 / 63 and found 14 / 17 damaged photos after decision rules. Its first-pass regions also covered more pixels than the mean regions. There is still a large gap between seeing part of a defect and outlining it reliably.

## What happens when we preserve existing warnings?

The following comparisons keep every mean warning and consult other methods only if the previous checks stayed silent. This favors retention of earlier hits and false alarms. An incorrect early warning can prevent a later method from correcting it.

| Checks after mean | Logical hits | Physical hits | Healthy alarms |
|---|---:|---:|---:|
| None | 131 / 131 | 27 / 28 | 4 / 4 |
| Peak | 137 / 139 | 37 / 39 | 7 / 6 |
| Spatial | 141 / 141 | 88 / 82 | 29 / 26 |
| Appearance | 153 / 152 | 101 / 102 | 57 / 45 |
| Spatial then appearance | 159 / 159 | 119 / 110 | 76 / 60 |
| Spatial then appearance then peak | 163 / 166 | 121 / 113 | 79 / 62 |

The extra hits came with a substantial increase in false alarms. Adding appearance to mean caused 2 / 22 healthy alarms on breakfast boxes and 34 / 7 on pushpins, including the three earlier pushpin alarms. That variation across seeds is a concern even though both runs use the same test photos.

## When should an extra warning count?

The [agreement comparison](normal_parts/shared_field_agreement.py) keeps every mean prediction. On remaining photos it compares four ways to confirm a new warning.

* **Both warn** keeps the spatial network's prediction whenever both networks raise an alarm, even at different locations.
* **Overlap** keeps only the cells highlighted by both networks.
* **Union** requires at least one shared cell and keeps both networks' complete highlights.
* **Vote** keeps cells highlighted by at least two of peak, spatial and appearance.

Agreement is measured on the shared 160 by 110 grid. All results are evaluated after resizing to the working photo dimensions. The two networks share training photos and features, so their errors can be correlated.

| Decision | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Mean only | 131 / 131 | 27 / 28 | 4 / 4 |
| Accept either network after mean | 159 / 159 | 119 / 110 | 76 / 60 |
| Both warn | 135 / 134 | 73 / 72 | 10 / 11 |
| Overlap | 134 / 133 | 68 / 68 | 5 / 5 |
| Union | 134 / 133 | 68 / 69 | 5 / 5 |
| Vote | 135 / 133 | 71 / 69 | 5 / 5 |

Requiring a common location limited extra healthy alarms to one per run. Vote found three more physical defects in the first run than union. Union had higher pooled structural Dice than overlap and vote on each product in both runs. We use union as a comparison for future work because the goal prioritizes pooled Dice. The other rules illustrate the tradeoff between more hits and more accurate outlines.

## Results with union after agreement

| Product | Mean structural Dice | New structural Dice | New logical Dice | New combined Dice | Physical hits |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 14.878 / 15.291% | 16.191 / 16.056% | 24.347 / 25.539% | 23.300 / 24.329% | 17 / 17 of 94 |
| Breakfast box | 19.970 / 19.872% | 24.655 / 21.998% | 58.294 / 57.988% | 51.768 / 51.041% | 16 / 13 of 90 |
| Screw bag | 1.304 / 1.400% | 20.145 / 14.699% | 0.119 / 0.000% | 0.750 / 0.436% | 12 / 13 of 82 |
| Pushpins | 1.716 / 1.599% | 14.499 / 17.801% | 0.865 / 0.851% | 1.439 / 1.614% | 19 / 21 of 81 |
| Splicing connectors | 0 / 0% | 7.744 / 9.128% | 3.043 / 3.046% | 3.322 / 3.413% | 4 / 5 of 85 |

Both runs touched the same 63 physical defects and 129 logical defects. They also warned on the same five healthy photos. A hit can be a single correct pixel. Both runs missed 358 physical and 423 logical defects entirely. The spatial agreement rule sacrifices many real detections, particularly on connectors. Allowing either network found 14 / 17 damaged connectors, compared with 4 / 5 under union.

The experiment shows that averaging loses some evidence. The larger gain came from comparing groups of measurements and checking whether the networks point to the same location. It still fails on many defects, especially logical problems involving freely moving parts. A useful next test is whether neighboring patches can establish component identity and relationships where fixed position has little predictive value. These retrospective results reflect benchmark-informed decisions. The [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) remains separate and unchanged.

## Reproduction

Run from the repository root with the five product folders in the order shown.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m normal_parts.shared_field_channels_report verify "${roots[@]}"
python -B -m normal_parts.shared_field_channels_cache .artifacts/channel_masks "${roots[@]}"
python -B -m normal_parts.shared_field_agreement verify .artifacts/channel_masks "${roots[@]}"
```

The [report](shared_field_channels_results.txt) checks the mean results against the previous study. Score rows give product, seed, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean Dice per damaged photo. The appearance method is named `unplaced`. Each `add_` row tests one fallback after mean. The `paired` sequence uses mean, spatial and appearance in that order. The `all` sequence adds peak last.

Candidate rows give the number of damaged photos with any overlapping candidate, total overlapping pixels and total candidate pixels on damaged photos. These counts include every region above the first cell cutoff after closing small gaps. They precede region ranking and photo-level rejection. Later checks can find defects beyond this initial set.

The cache command regenerates the predictions and checks the full comparison before packing the masks. The [agreement report](shared_field_agreement_results.txt) checks the mean and paired controls against the original report. Stability rows count photos where both runs hit, only seed 42 hit, only seed 7 hit or neither hit. For healthy photos the same columns count alarms.
