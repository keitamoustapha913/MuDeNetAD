# Is a section missing from the side of a screw?

Two physical defects went undetected even after the [inventory detector learned to follow each shaft](SHARED_DENSE_PREFIX.md). On bag 021 the damage was close to the head. On bag 034 the threads were disrupted near the tip. Looking at the inventory alone gives little evidence of a problem because the screws are present.

## Use the alignment to inspect the surface

The [experiment](normal_parts/shared_dense_flank.py) uses the inventory network's estimate of each length to choose between the two normal lengths. It then aligns the visible material to a profile learned from healthy parts. The network sees the two screws as straight horizontal strips regardless of their positions in the bag.

We reused the [earlier thread detector](SHARED_THREAD_CONTEXT.md) and [outline model](SHARED_THREAD_EXTENT.md) with these new alignments. We refit their weights on the first 96 healthy training bags. The training edits removed material along the edge of a strip and displaced the surrounding texture. Their known locations supplied the training labels.

The detector measures the strength of the warning and how far the proposed outline extends into the part. A candidate also needs repeating texture across from the damaged area. We use 96 healthy training and 60 validation photos to set upper limits on strength and depth for supported candidates. The final check requires both limits to be exceeded. It skips any photo that already has a warning.

A second outline model learns to include distorted material near the gap. It selects a cutoff by comparing predicted outlines against simulated chips and distortions on validation images. Both runs selected a cutoff of 1.

## Results on 341 test bags

Pairs give seeds 42 / 7. A hit means at least one correctly highlighted pixel. The [full report](shared_dense_flank.txt) lists all changed predictions.

| Method | Physical hits / 82 | Healthy alarms / 122 | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 76 / 75 | 0 / 0 | 83.223 / 82.858% |
| Warning score alone | 78 / 77 | 1 / 0 | 83.340 / 83.067% |
| Depth alone | 78 / 77 | 1 / 3 | 83.475 / 82.400% |
| Both without opposite texture | 76 / 77 | 0 / 0 | 83.223 / 83.067% |
| Both with opposite texture | 78 / 77 | 0 / 0 | 83.507 / 83.067% |
| Second outline model at zero | 78 / 77 | 0 / 0 | 83.653 / 83.254% |
| Second outline model at calibrated cutoff | 78 / 77 | 0 / 0 | 83.639 / 83.228% |

The calibrated cutoff performed slightly worse than zero on the real benchmark. We kept the choice made using simulated validation defects for the next experiment.

| Photo | Initial outline Dice | Calibrated outline Dice |
|---|---:|---:|
| 021 | 91.12 / 81.64% | 86.95 / 78.27% |
| 034 | 40.31 / 31.36% | 74.46 / 72.43% |

The calibration improved coverage of distorted threads in 034 while losing some correct pixels in 021. Mean structural Dice per damaged photo rose from 73.156 / 72.290% to 75.124 / 74.128%. Both runs retained all 137 logical hits. The 85% pooled structural target remains unmet in this experiment.

The two-length assumption, alignment windows, simulated defects and opposite-side check are hand designed. Benchmark failures guided development. The results describe the stand-alone inventory route on screw bags. The main five-product inspector is unchanged.

## Reproduce

Run from the repository root in the project environment.

```bash
python -m normal_parts.shared_dense_flank .artifacts/cross/screw_bag \
  42 shared_dense_prefix_42.txt.xz 7 shared_dense_prefix_7.txt.xz
python -m unittest tests.test_shared_dense_flank
```

Add `--save-to DIRECTORY` before the first seed to save the calibrated predictions. Choose an empty directory. Both archives matched the independently cached replay on all 682 predictions.
