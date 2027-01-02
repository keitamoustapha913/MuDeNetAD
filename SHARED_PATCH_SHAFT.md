# How long is each part?

The [standalone inventory detector](SHARED_PATCH_SURVIVAL.md) left 49 / 52 of 137 logical screw bag defects without a single correct pixel. In the first run, 21 misses occurred among the 24 photos numbered 089–112. A template describing a complete healthy part can align poorly with a much shorter replacement. When two objects touch, it can also follow the wrong object.

## Find the head and learn where the shaft stops

Only screw bags qualified for the earlier inventory check. The new comparison requires two different lengths with one expected item of each length. It uses no supplied locations, dimensions or product names.

1. Reuse the [landmark network](SHARED_PATCH_ANCHOR.md) trained from recurring bright ends in healthy examples. Take the two strongest peaks. Estimate the two expected extents and a transverse sampling radius from the healthy templates. This gave approximately 103 and 151 pixels from the landmark and a radius of 13 at a long image edge of 640 pixels.
2. Compare 144 directions around each landmark. The first method favors a bright middle and darker sides. To handle touching parts, measure the average frequency spectrum along the training strips and select the strongest frequency above the broad brightness changes. Both runs found a repeat distance of 4.43 pixels. Repeat the angle search with extra weight on this frequency.
3. For each aligned strip, measure brightness and fine texture in four bands along its length. A strong brightness drop within one radius of a familiar length gives a provisional endpoint on healthy training photos. Skip uncertain examples. Train a one-dimensional convolutional network to classify columns before and after the endpoint, ignoring the region near the landmark and a narrow band around the estimated tip.
4. Predict the endpoint that maximizes cumulative evidence for a continuous shaft. Estimate the typical lengths from the median provisional endpoints. Flag a shaft ending more than half the distance between typical lengths below the shorter one, subject to landmark and contrast checks. The direct control uses the brightness drop alone. The agreement version also requires a strong drop near the neural prediction.
5. If the companion looks short, show the interval up to the expected long endpoint. Otherwise show the interval up to the short endpoint. For duplicated sizes, measure neural shaft evidence in the interval between the two lengths. If both estimates agree on presence or absence more strongly than any healthy training or validation pair, show both possible replacement intervals.

The model trains on 96 healthy bags and uses 60 more for calibration. All variants keep earlier nonempty warnings. The sampling geometry, frequency selection, training label rules, conflict cutoffs and output strips are engineered.

## Prevent counting one screw twice

Some false alarms came from measuring the same shaft in opposite directions. A reflection near the edge of a bag also resembled a head. The first safeguard declines an early endpoint within two radii of the other head and requires at least one distinct endpoint for a duplicate warning. The second rejects opposed tracks with midpoints within two radii and checks that texture near both starts reaches the weakest training example. These decisions were informed by benchmark failures.

## Results

Pairs show seeds 42 and 7. A hit means at least one correctly highlighted pixel. The mean gives each logical defect equal weight. Pooled scores include false positives on healthy photos.

| Method | Logical hits of 137 | Mean logical Dice | Pooled logical Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Earlier inventory check | 88 / 85 | 48.108 / 47.007% | 85.431 / 85.470% | 5 / 5 |
| Brightness alone with companion | 103 / 100 | 53.530 / 52.804% | 85.385 / 85.456% | 10 / 10 |
| Neural extent with companion | 101 / 99 | 53.973 / 53.320% | 85.466 / 85.509% | 8 / 8 |
| Texture alignment and direct extent with companion | 104 / 101 | 54.608 / 53.869% | 85.462 / 85.520% | 8 / 9 |
| Texture alignment and neural extent, short target | 102 / 101 | 53.551 / 52.983% | 85.493 / 85.537% | 7 / 7 |
| Texture alignment and neural extent with companion | 102 / 101 | 54.623 / 54.592% | 85.505 / 85.569% | 7 / 7 |
| Duplicate sizes only | 94 / 90 | 50.367 / 49.698% | 85.450 / 85.506% | 8 / 7 |
| Agreement or duplicate | 104 / 101 | 55.205 / 55.082% | 85.511 / 85.587% | 10 / 9 |
| Neural extent or duplicate with distinct endpoints | 105 / 105 | 56.056 / 56.795% | 85.534 / 85.638% | 7 / 7 |
| Both safeguards with agreement or duplicate | 103 / 101 | 55.178 / 55.082% | 85.576 / 85.656% | 5 / 5 |
| Both safeguards with neural extent or duplicate | 105 / 105 | 56.056 / 56.795% | 85.582 / 85.673% | 5 / 5 |

Using the companion helped place the outline, with no change in the number of hits. The second safeguard removed two healthy alarms per run without losing correct overlaps. The final method gained **17 / 20 logical hits**. All 37 newly added masks across the two runs overlapped a logical defect. There were no changes on structural or healthy photos. The direct and neural controls show no consistent advantage in hit count for the neural extent alone.

| Pooled Dice | Earlier result | Final result |
|---|---:|---:|
| Logical | 85.431 / 85.470% | 85.582 / 85.673% |
| Structural | 30.641 / 32.211% | 30.641 / 32.211% |
| Combined | 84.063 / 84.183% | 84.214 / 84.385% |

The [full report](shared_patch_shaft_results.txt) includes the two orientation searches and controls. Each run still misses 32 logical bags. Structural localization is well below the 85% target. The detector depends on recurring sizes, visible landmarks and a stable texture pattern. Some ordinary bags contain two nearly touching screws and can fail the separation check. Development included reviewing benchmark photos, so this remains a retrospective study.

Keeping the other categories unchanged from the [connector continuity study](SHARED_PATCH_CONTINUITY.md) gives **445 / 447 logical hits of 561**, **209 / 218 physical hits of 432** and **42 / 35 healthy alarms of 575**. The main inspector is unchanged.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=33554432 MALLOC_MMAP_THRESHOLD_=8388608
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_shaft \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_shaft_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_shaft tests.test_shared_patch_survival
```

The fresh five-product run before adding the two safeguards reproduced all 110 lines shared with the final report. The final evaluation retrained the landmark and shaft networks from saved upstream inventories and surface predictions. A separate replay of saved aligned strips and earlier predictions matched all 138 numeric rows, with OpenCV pixel counts and an independent calculation of hits, alarms and both Dice measures.
