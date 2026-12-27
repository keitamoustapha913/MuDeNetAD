# When the whole tray moves

If the camera moves, every pin can seem out of place. Matching every expected position to a different detection also forced occasional distant matches in the [size experiment](SITE_ZOOM.md). We tested whether learning to trust groups of pins that move together would improve their outlines.

The shared selector found a stationary layout only for pushpins. Each expected position takes its closest candidate among the strongest detections. During training we move healthy sets of centers by a known translation, rotation and scale, then replace 12% of the offsets on average with random noise. A small network learns how much to trust each candidate from its disagreement with the current estimate. Three weighted fits estimate the common motion. We move the expected regions and scale their typical areas accordingly.

## What changed on the original photos?

The final review revises an existing warning only if its pixel count matches the fixed layout warning and both layouts raise an alarm. Equal areas can occur for different shapes. This hand-designed safeguard preserves alarm counts and cannot recover an absent warning.

| Pushpin logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous pooled | 91.99% | 91.99% |
| Updated pooled | 92.69% | 92.72% |
| Previous mean per defective photo | 87.51% | 87.53% |
| Updated mean per defective photo | 88.16% | 88.29% |

[Five-product results](FIVE_PRODUCT_PROGRESS.md) combine fresh tray predictions with archived earlier counts. The fixed baseline matched the archived counting stage. A second fit reproduced all saved tray counts for both starts. We reused the same benchmark during development, so this is a retrospective comparison.

## Simulating camera movement

We separately transformed 138 healthy and 91 logically defective tray photos by up to 4 degrees, 4% scale change and 14 pixels per axis. The table measures the counting stage alone, before later checks for dividers and other problems. Each pair shows seeds 42 and 7.

| Method | Pooled logical Dice | Healthy alarms | Complete logical misses |
|---|---:|---:|---:|
| Fixed | 76.88 / 75.84% | 41 / 42 | 16 / 16 |
| Equal weights | 92.55 / 92.56% | 0 / 0 | 13 / 13 |
| Least median of squares | 92.67 / 92.62% | 0 / 1 | 13 / 13 |
| Learned weights | 92.68 / 92.69% | 0 / 0 | 13 / 13 |

Alignment explains most of this gain. On 69 healthy validation trays at native size, conventional least median of squares gave lower average center error after simulated movement (1.12 pixels versus 1.26 and 1.15). At 80% size learned weights reduced that error from 2.08 to 1.45 and 1.40 original pixels. These synthetic views do not establish performance with a new camera.

## Reproduce

Run from the repository with the vision environment active. Supply the five extracted dataset directories in the order shown.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.site_pose_centers "${roots[3]}"
python -m normal_parts.site_pose_check "${roots[@]}"
python -m normal_parts.site_pose_results "${roots[@]}"
python -m unittest tests.test_site_pose
```

The check refits and compares with the compressed archive. The results command uses saved counts and checks annotation areas against the source masks.
