# Finding a smaller copy of a normal part

The [independent contour check](SITE_PAIR_SUPPORT.md) removed the remaining false alarms but left four damaged bags without overlap at both seeds. In damaged photo 070 there was an extra ring smaller than the normal parts. The normal-size search had already found the expected four components. It did not explain the extra one.

## Method

The [new review](normal_parts/site_template_scale.py) transfers the [multi-scale search](SITE_RADIAL_REVIEW.md) to the template learned by the set completion pipeline. We use the search region, candidate count and median appearance estimated from healthy photos. Only the screw bag collection used this route. The review runs only on empty predictions with the expected number of confident matches.

After excluding the detected centers, the model searches at four sizes away from the typical scale. We check two measurements at the same candidate. The first is similarity to the resized template. The second measures whether directions around the center follow its brightness profile. Both must exceed the strongest healthy reference response. We measure the first maximum separately at each size and the second across sizes.

Using only the 60 validation photos raised an alarm on healthy photo 071. A reflection there gave a template score of 0.535 and a directional score of 0.876. Including the 360 normal training photos in calibration raised the corresponding limits from 0.526 and 0.844 to 0.625 and 0.877. The extra part in damaged photo 070 scored 0.774 and 0.913 at a smaller size. Its thresholds were 0.658 and 0.877.

To trace the outline, we measure brightness beyond the candidate so we can see the outer edge. We separate dark and light values with Otsu's method and keep the contiguous bright band around the strongest radius. This assumes a roughly circular component. It does not infer a general shape model.

## Matched replay

We fitted the new stage twice, once from arrays and once from the source files. Both runs changed only damaged photo 070 among 341 bags at either seed. The new mask had 616 pixels, of which 597 overlapped the 685 annotated pixels. Dice reached 91.776%. All existing warnings stayed unchanged.

| Screw bag measure | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 92.106 / 91.275 | 92.106 / 91.275 |
| Pooled structural Dice (%) | 85.640 / 84.991 | 85.870 / 85.224 |
| Mean structural Dice per damaged photo (%) | 78.486 / 77.836 | 79.605 / 78.955 |
| Pooled combined Dice (%) | 91.977 / 91.150 | 91.982 / 91.154 |
| Damaged photos with overlap out of 82 | 78 / 78 | 79 / 79 |
| Healthy alarms out of 122 | 0 / 0 | 0 / 0 |

## All five products

The table combines the updated bag counts with the other four collections from the preceding evaluation. Pairs show seeds 42 and 7. We checked reference pixel counts across all 1,568 photos.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice per defective photo (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 85.925 / 85.976 | 86.182 / 86.070 | 85.961 / 85.989 | 78.072 / 78.097 |
| Breakfast box | 85.783 / 86.828 | 87.260 / 86.103 | 86.115 / 86.662 | 56.280 / 56.277 |
| Screw bag | 92.106 / 91.275 | 85.870 / 85.224 | 91.982 / 91.154 | 79.285 / 79.295 |
| Pushpins | 91.545 / 91.168 | 85.745 / 85.466 | 91.447 / 91.073 | 75.875 / 75.124 |
| Splicing connectors | 87.389 / 87.395 | 86.574 / 86.430 | 87.345 / 87.343 | 50.790 / 50.381 |
| All five | 88.770 / 88.700 | 86.851 / 86.067 | 88.580 / 88.437 | 68.860 / 68.658 |

Both seeds pass all 15 pooled targets on this development benchmark. No alarms occurred on 575 healthy images. The detector missed 40 / 41 of 561 logical cases and 112 / 113 of 432 damaged products. The largest structural miss count was 50 of 90 breakfast boxes at both seeds. Connector logical localization missed 22 of 108 cases at both seeds.

The structural result is sensitive to individual bags. Removing damaged bag 061 from the calculation lowers pooled structural Dice to 84.768 / 84.058%. The two seeds use the same test images. Benchmark feedback informed the design, including the response to the reflection. The system still uses engineered routing, shape assumptions and thresholds. These results do not establish blind generalization or fully neural discovery.

## Full refit

A fresh end-to-end run of `--template-scale` finished successfully. All five product rows and the combined row matched the replay above to the displayed precision at both seeds. The run reproduced 521 / 520 logical and 320 / 319 structural photos with overlap, for 841 / 839 of 993 defective photos in total. Neither seed raised a healthy alarm. This check covers the template-scale configuration before the later paired attachment and link continuity reviews. It uses the same benchmark images.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --template-scale "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--pair-support` for the preceding configuration.
