# Can the inspector recognize the wrong pair without a warning first?

The [earlier connector review](SHARED_PARTNER_EXTENT.md) could draw a better outline only if another detector had already marked most of the wire and enough of both housings. Those conditions kept it from redrawing two damaged wires as incorrect assemblies. They also made it impossible to recognize a mismatch from a blank starting mask.

The [new review](normal_parts/shared_link_memory.py) decides directly from each photograph. A familiar wire with two incompatible housings should trigger a warning. A wire whose color is unfamiliar provides little evidence about the correct housing size.

## Learning when to trust the wire

The model stores median link colors and corresponding mean support heights from the first 96 healthy training images. A radial basis network learns three parameters that govern how strongly each color channel affects similarity. During training each example must predict its height from the other 95. This prevents a perfect answer from looking up itself.

The network uses the same similarity weights to reconstruct color. If the reconstructed color differs from the observed one by more than the largest healthy error, the review defers to the existing inspector. Training examples exclude themselves for calibration. Validation examples use the full training memory. The validation images set tolerances together with the training examples and never enter the memory.

The average healthy validation height error was 1.583 pixels, compared with 3.040 / 3.288 for the earlier neural predictor and 1.661 for five nearest colors. Lower height error did not translate directly into better defect outlines.

## Why check each housing separately?

Two healthy assemblies, 031 and 104, measured about 180.5 pixels tall. The predicted height was about 175.75. Their differences barely exceeded the 4.696 pixel maximum healthy error for the average height. That average hides some ordinary measurement variation. Calibrating on individual supports gave a 6.175 pixel limit. We require both supports to exceed that limit in the same direction. The review also checks that the two supports agree within healthy variation.

The independent decision uses no previous warning, link span cutoff, link thickness cutoff or minimum painted area. When it fires, the earlier neural height estimator and geometric drawing procedure produce the outline. Otherwise the preceding material inspector supplies the prediction. This replaces the earlier guarded review in the replay.

## Comparison on all 312 connectors

Each pair shows seeds 42 and 7. Both use the same test images. The memory uses deterministic fitting. The two runs vary the upstream training and the neural predictor used to draw the final outline.

| Decision and drawing method | Logical Dice | Structural Dice | Healthy alarms |
|---|---:|---:|---:|
| Previous guarded review | 94.752 / 94.751% | 88.341 / 88.528% | 0 / 0 |
| Ignore unfamiliar colors, draw with memory | 90.751 / 90.759% | 72.733 / 72.873% | 0 / 0 |
| Check color and average height, draw with memory | 94.514 / 94.525% | 85.036 / 85.212% | 2 / 2 |
| Check color and each support, draw with memory | 94.722 / 94.734% | 88.341 / 88.528% | 0 / 0 |
| Check color and each support, draw with earlier neural predictor | 94.752 / 94.751% | 88.341 / 88.528% | 0 / 0 |

In the last row, the direct detector fired on logical photos 071 through 082 alone. The masks matched the previous review pixel for pixel in both runs. The other four products did not pass the existing paired attachment discovery step. This removes a dependency on an earlier warning for these 12 cases. It adds no new detections or Dice points.

The shape extraction, paired-support assumption and outline geometry remain hand-designed. The benchmark informed the choice to check each support separately. A blind test is still needed.

## Reproduction

The [replay](normal_parts/shared_link_memory_report.py) uses the archived starting masks for comparison and fallback. The direct detector itself receives only the image. In the [report](shared_link_memory.txt), direct counts its decisions, and changed counts masks different from the earlier guarded review.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_link_memory_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
```
