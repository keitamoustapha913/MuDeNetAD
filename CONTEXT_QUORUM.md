# Do independent gap models agree on the location of damage?

The [split audit](CONTEXT_SPLIT.md) found that changing healthy training photos introduced up to four alarms on healthy test bags. Every fit also flagged healthy audit photo 111. Requiring several fits to flag the same photo cannot resolve that shared error. We tested whether requiring them to mark the same pixels helps.

## Method

The [review](context_quorum.py) trains two networks with seeds 42 and 7 on each of two disjoint healthy training subsets. They share the same validation photos for calibration. Each pair selects its own method from synthetic and intact practice examples. If either pair declines, the whole review abstains. Only screw bags qualified across both practice assignments on the five collections.

Assignment 13 pairs fit group 0 with practice group 1 and fit group 2 with practice group 3. Assignment 31 switches the practice groups. Each network contributes one expanded binary mask. A missing warning contributes no votes. Only photos with an empty earlier prediction are eligible.

- **Core** retains pixels marked by at least two, three or four networks.
- **Grow** starts from the same pixels and includes every connected part of the union touching them. It can recover edges that only one network found. It can also include unrelated pixels joined by a thin bridge.

The [runner](context_quorum_check.py) refits the four networks and uses the previously selected settings. It verifies calibration limits, healthy alarm indices and all individual test counts before saving the combined counts. The [report](context_quorum_report.py) checks that growth and voting have compatible pixel counts and applies the same combined predictions to both upstream inventory fits.

## Reproduction

Use the existing vision environment and split archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_quorum_check .artifacts/cross/screw_bag | cmp - context_quorum.txt
python -B -m context_quorum_report
python -B -m unittest tests.test_context_quorum tests.test_context_split
```

For live inference call QuorumReview.learn with sorted healthy training images and separate healthy validation images. Set swap=True for assignment 31. If the result is available, pass the photo, existing boolean mask and a strategy such as "grow3" to its refine method.

## Results on screw bags

Pairs of values use upstream seeds 42 and 7 respectively. The four gap networks are shared across both upstream fits. Healthy alarms count photos among 120 reserved controls and 122 healthy test bags. The last two columns compare pooled structural Dice on the same development photos.

| Assignment | Votes | Control alarms | Test alarms | Physical overlaps / 82 | Core Dice | Grow Dice |
|---|---:|---:|---:|---:|---:|---:|
| 13 | 2 | 1 | 0 | 40 / 39 | 51.54 / 52.65 | 53.20 / 54.37 |
| 13 | 3 | 1 | 0 | 38 / 37 | 50.44 / 51.54 | 52.08 / 53.25 |
| 13 | 4 | 1 | 0 | 37 / 36 | 50.02 / 51.13 | 50.08 / 51.26 |
| 31 | 2 | 2 | 1 | 40 / 39 | 52.89 / 53.99 | 53.50 / 54.66 |
| 31 | 3 | 1 | 0 | 39 / 38 | 51.25 / 52.32 | 53.49 / 54.65 |
| 31 | 4 | 1 | 0 | 38 / 37 | 50.34 / 51.45 | 52.60 / 53.77 |

Three votes cleared healthy test bag 064 and control 49 in assignment 31. Even four votes retained a false warning on control 111 in both assignments. A shared error survives spatial agreement. Three votes with growth kept logical Dice at 84.33% and 84.35% and combined Dice between 83.75% and 83.81%. Compared with the original single-fit choice on group 0 with practice group 1, assignment 13 improved structural Dice by 1.92 and 0.94 points but lost one physical overlap at upstream seed 7.

### Is growth consistently helpful?

No. In assignment 13, growing the three-vote core on bag 009 recovered 2,577 additional correct pixels with only nine additional wrong pixels. On bag 001 it gained two correct pixels and added 668 wrong pixels. Across both upstream fits and assignments, growth helped four or five damaged photos and hurt three or four per comparison.

Keeping the core on the largest gain, bag 009, reduces the pooled benefit of growth to between −0.03 and +0.60 percentage points. This sensitivity check uses the annotations only to explain results. The actual decision never singles out a photo.

These results support investigating how to distinguish useful extensions from excess area. Agreement alone still misses at least 42 of 82 damaged bags in this experimental pipeline. All comparisons reuse the development photos, and the [full hybrid benchmark](SURFACE_JOINT.md) remains unchanged.
