# Finding exposed background in torn packaging

A hole in transparent packaging can show the same dark surface we see outside the product. A fixed outline can mistake a normal fold for a tear. We tested whether a network could infer the missing material from the shape of the product in the current photo.

## What the detector learns

We estimate background brightness from the image margins in every tenth normal training photo. We compare the area covered in over 90% of these photos with the average foreground area. The check requires a coverage ratio above 0.9 and a foreground covering between 10% and 95% of the image. Only screw bags qualified across all five collections. Their ratio was 0.972, compared with 0.720 for bottles.

We reuse two networks from earlier experiments. The [first network](normal_parts/outline_completion.py) sees normal silhouettes with randomly erased polygons and learns to restore them. A gap receives more weight if it has several missing pixels nearby. We record the largest normal gap score near each location across training and validation. This lets a small interior gap trigger a warning even when natural folds elsewhere would have raised the threshold. The [second network](normal_parts/mobile_boundary.py) learns to recognize artificially roughened patches. It follows connected rough edges near each gap.

An earlier warning can be replaced when a gap exceeds the global limit, covers at least half the area of its expanded mask and disagrees strongly with the earlier warning size. The earlier area must exceed three times the expanded area or fall below one third of the original gap area. These rules and the scale choices are hand designed. Benchmark failures guided development.

## Results on 82 physically damaged bags

Each pair shows seeds 42 and 7. The first five checks after the baseline fill empty predictions only.

| Stage | Structural Dice | Mean Dice per damaged photo | Complete misses |
|---|---:|---:|---:|
| [Previous stage](MOTIF_DAMAGE.md) | 44.29% / 43.94% | 33.15% / 33.04% | 41 / 41 |
| Fixed average silhouette | 44.29% / 43.94% | 33.15% / 33.04% | 41 / 41 |
| Predicted outline with one global limit | 46.34% / 46.07% | 36.99% / 36.99% | 36 / 36 |
| Local limits | 46.77% / 46.63% | 38.29% / 38.52% | 33 / 33 |
| Expand gaps by four pixels | 48.59% / 48.40% | 40.20% / 40.24% | 33 / 33 |
| Follow rough edges | 49.10% / 48.98% | 40.94% / 41.05% | 33 / 33 |
| Also replace conflicting warnings | 53.01% / 52.87% | 42.95% / 43.11% | 32 / 32 |

Ten predictions changed in each run. Nine previously missed defects received overlapping warnings. On photo 003 the previous warning covered only 28 of 2,669 marked pixels and highlighted 9,120 pixels in total. The new predictions covered 2,058 and 2,203 marked pixels with 2,200 and 2,420 predicted pixels. No logical or good predictions changed.

A separate count across all bags found 148,078 marked physical defect pixels, 65,974 and 67,906 correctly covered pixels, and 100,826 and 108,821 predicted pixels. This still falls well short of 85% structural Dice. A tear that exposes no background can escape the check, as on photo 014.

## Small-hole diagnostic

We placed a disk of background brightness at a random interior location on each of 60 good validation photos, using the same centers at three radii. Before rim expansion both runs found all 60 holes at radii of 11 and 22 pixels. They missed all 60 at radius 5. The minimum local limit was higher than the small holes' scores.

We added a fallback that requires the entire gap to lie well inside the consistently covered foreground. It uses a score above one and only fills empty predictions. It recovered all 60 small holes in both runs, covering 4,140 of 4,860 edited pixels with no extra pixels. This fallback changed none of the 341 real test predictions. The diagnostic uses calibration photographs and simplified holes, so it gives no independent evidence of improved detection on real small defects.

## Reproduction

Run `python -m normal_parts.stable_outline_results` to replay the [five-product comparison](FIVE_PRODUCT_PROGRESS.md). To refit the stage and print the synthetic counts, run the following in the project environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for seed in 42 7; do
    for root in .artifacts/cross/{screw_bag,breakfast_box} .artifacts/five/{pushpins,splicing_connectors} ~/Downloads/juice_bottle; do
        python -m normal_parts.stable_outline_check "$root" "$folder" "$seed"
    done
done
python -m normal_parts.stable_outline_results "$folder"
```

The diagnostic prints photo count, overlapping predictions, correctly covered pixels, edited pixels and predicted pixels in that order. Separate fits of the two networks reproduced the joint training run's compressed bag report at each seed. After adding the small-hole check we re-evaluated every bag and verified identical reports. Earlier stages are replayed from counts. Matching counts do not prove pixel-by-pixel identity.
