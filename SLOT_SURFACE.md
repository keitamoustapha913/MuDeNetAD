# Where should the missing part have been?

The [colour detector](COLOUR_SUPPORT.md) often missed bent tips because the metal kept its usual colour. A broken handle also sometimes triggered a warning across an entire compartment. We used the [repeated positions](CONSTELLATION.md) to decide when to inspect a single object more closely.

The same discovery procedure ran on good photographs from all five collections. Only pushpins qualified at both training starts. The detector found 15 recurring positions. It estimates a typical coloured area from training photos and skips this stage if any position has less than a quarter or more than 1.4 times that area. This keeps empty compartments and surplus objects with the earlier inventory detector. The fractions are hand selected.

We reused the [axis completion model](normal_parts/axis_completion.py) with a foreground estimate from the learned colour threshold. After aligning normal objects, the median appearance showed a thin extension from 21 to 55 pixels along the object axis. A neural network learns to predict its direction from the main body. The visible extensions of intact objects supply the training targets. Normal validation photos establish how short the body and how weak the extension can appear. An unusually short body triggers template matching to the surviving fragment. An unusually weak extension triggers a comparison between the expected and visible paths.

## What changed on 81 damaged pushpin photographs?

Each pair shows training starts 42 and 7.

| Method | Pooled structural Dice | Mean Dice per damaged photo | Complete misses |
|---|---:|---:|---:|
| Previous | 47.51% / 29.88% | 28.76% / 28.51% | 50 / 45 |
| Reconstruct shortened bodies | 57.32% / 58.24% | 42.53% / 42.05% | 34 / 32 |
| Also fill empty predictions with straight extensions | 62.02% / 62.63% | 62.05% / 61.56% | 10 / 8 |
| Use neural direction for those extensions | 62.67% / 63.10% | 63.15% / 62.32% | 10 / 8 |
| Allow both kinds of reconstruction to replace earlier warnings | 62.85% / 63.36% | 63.81% / 63.20% | 9 / 7 |

Alignment and completion account for most of the gain. Neural direction improved pooled Dice by 0.65 and 0.47 percentage points against the straight control. The final change recovered photo 013, where the previous colour warning missed the defect. On photo 015 the fitted fragment pointed the wrong way. It covered only 51 of 473 marked pixels. At seed 7 the earlier mask covered all 473 but also highlighted 15,160 healthy pixels.

Neither run changed logical predictions or triggered a good pushpin alarm. Across all five products the mean structural Dice per photo rose from 32.15% and 30.96% to 38.72% and 37.47%. These remain development results. Inspection of benchmark failures informed the choice of checks. The model still relies on engineered assumptions about elongated objects and their visible extensions.

## Verification

Run `python -m normal_parts.slot_surface_results` to replay the archived counts. To refit the new stage and replace its archive, run the following in the project environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for seed in 42 7; do
    for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} ~/Downloads/juice_bottle; do
        python -m normal_parts.slot_surface_check "$root" "$folder" "$seed"
    done
done
python -m normal_parts.slot_surface_results "$folder"
```

A second pushpin fit produced byte-identical compressed reports at each start. Reports contain calibration values and pixel counts for 310 photos. Earlier stages used archived counts. This check does not establish pixel-for-pixel equality of the masks.
