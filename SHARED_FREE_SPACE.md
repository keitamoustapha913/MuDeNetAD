# Where could a missing part be?

Imagine a bag with one washer missing. A photograph cannot reveal exactly where the washer would have landed. The inspector used to highlight the whole area where parts normally move. On 48 bags this included places occupied by visible parts. Because these warnings cover so many pixels, improving their outlines could make a substantial difference even though the inspector already found every logical defect.

## What changed

We fit the existing repeated-part detector and enclosure discovery on each collection using the first 96 healthy training photos and healthy validation photos. Only screw bags qualified in both runs. The new review acts only when the previous mask exactly matches the learned enclosure or the hull around normal part centers. An unrelated warning of the same size stays untouched.

1. Find the rectangle around the learned enclosure. Use the typical outer frame of healthy examples to move that rectangle with the current package. Keep only the visible foreground inside it.
2. Compare brightness with the median healthy view. Learn a brightness cutoff using Otsu's method on positive differences inside the normal enclosure. Close small gaps using the learned template width and fill enclosed holes to estimate occupied space.
3. Remove occupied space from the projected region. Keep the previous warning if the frame is unavailable or the result is empty.

A small convolutional network also learned to imitate the occupied areas on healthy photos. It saw brightness, changes from the reference and local texture. Its outlines improved on the original warning in both runs. The direct calculation did better, so the network remains a comparison.

## What changed on the benchmark

Each pair shows seeds 42 and 7. All values are percentages.

| Method | Pooled logical Dice | Mean logical Dice per photo |
|---|---:|---:|
| Previous | 93.073 / 92.788 | 85.635 / 85.969 |
| Use the full learned enclosure | 93.073 / 93.087 | 85.635 / 86.097 |
| Exclude occupied space only | 94.816 / 94.832 | 86.283 / 86.745 |
| Follow the package only | 93.937 / 93.951 | 85.949 / 86.411 |
| Follow the package and exclude network predictions | 95.286 / 95.471 | 86.454 / 86.977 |
| **Follow the package and exclude visible parts directly** | **95.623 / 95.639** | **86.578 / 87.039** |

Both runs improved 47 logical outlines. Photo 113 fell from 94.36% to 94.25%. An independent recount of the saved masks found 486,238 / 482,696 fewer incorrectly marked pixels but also 88,795 / 45,009 fewer correctly marked pixels. Combined Dice rose from 92.930 / 92.653% to 95.424 / 95.442%. All 82 physical damage masks and 122 healthy masks stayed identical per run.

The review assumes a visible package against a darker background and bright parts. It can discard valid pixels. It estimates plausible free space and cannot infer a missing object's exact location. Benchmark errors informed the design and comparison. A blind test on new products is still needed.

## Reproduction

The recorded comparison refit the review and neural control, reused the previous inspector's saved predictions and reloaded the annotations for all 341 bags per run. Previous scores match the joint rows of the [earlier study](SHARED_THREAD_EXTENT.md). The four ineligible collections keep their previous predictions. To regenerate with the previous inspector fitted from scratch, run from the project root with the five dataset paths in the order shown.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_free_space_report \
    "$seed" ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Run 42](shared_free_space_42.txt) and [run 7](shared_free_space_7.txt) list seed, collection, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms, mean structural Dice, changed masks, mean logical Dice, logical improvements and regressions. The selected method is called `joint`.
