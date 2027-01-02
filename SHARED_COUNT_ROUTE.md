# Do individual part counts recover the logical defects missed by regional matching?

The [regional composition experiment](SHARED_REGIONAL_TALLY.md) measured how much of each appearance group was present. A small part can disappear while changing the overall mixture very little. Here we compare that method with existing models that detect individual parts, classify them and check their counts.

## When does counting apply?

The same [selection procedure](normal_parts/shared_count_route.py) runs on each collection without using its name as an input to the detector. It starts with the first 96 healthy training photos and checks stability on separate healthy validation photos. A learned pattern must yield repeatable counts. Its classified parts must also give a reliable inventory containing at least two identities. If these conditions fail, the earlier regional result passes through unchanged.

The comparisons reuse previously developed models. The new experiment measures how they interact and where one can replace an incorrect prediction. We train each model separately for each category. The count stability tests, template matching, mask construction and choice of which branch to trust include hand-designed rules. This does not establish fully neural reasoning or generalization to unseen products.

## How predictions are combined

The regional baseline keeps the earlier patch score if it produced a mask. Otherwise it uses the independent regional comparison with material outlines. The other branch has five stages.

1. **Count** checks the number of [repeated compact parts](SHARED_OCCURRENCES.md).
2. **Mix** adds [learned identities](SHARED_PART_MIX.md), a confidence test and estimates of the enclosure and part silhouettes. This comparison changes the masks as well as identity reasoning.
3. **Prior** checks [remaining material](SHARED_RESIDUAL_SETS.md) after covering the compact parts.
4. **Baseline** adds [elongated parts](SHARED_RESIDUAL_COUNT.md) and checks their lengths and inventory.
5. **Complete** adds a second search for [partially damaged components and color changes](SHARED_RESIDUAL_REPAIR.md).

For each stage we take its nonempty mask first, otherwise keeping the regional result. We also try reversing the order for the complete model and using it alone. We select whole predictions, so the [evaluation](normal_parts/shared_count_route_report.py) can use the pixel counts attached to each candidate mask. Only the predicted pixel count determines which mask wins. It never uses the true defect type or overlap to choose a candidate. The two branches use the same sorted photo lists and evaluation resolution.

## Results

Only screw bags passed both healthy inventory checks. The model found four compact parts with a typical split of two of each learned identity. The longer-part branch learned a count of two with one of each length group. In the other four categories the procedure retained the earlier regional predictions. Failure to qualify does not imply the products lack recurring parts.

Each pair gives seeds 42 and 7. A touch means at least one correct pixel. Larger defects contribute more to pooled Dice.

| Screw bag method | Logical Dice | Logical touches of 137 | Mean logical Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Regional only | 4.74 / 7.03% | 18 / 12 | 1.34 / 1.37% | 7 / 10 |
| Count first | 30.96 / 30.24% | 38 / 33 | 12.86 / 12.09% | 7 / 10 |
| Mix first | 78.13 / 76.27% | 56 / 51 | 33.14 / 31.21% | 7 / 10 |
| Remaining material first | 88.91 / 87.84% | 64 / 61 | 40.13 / 38.71% | 7 / 10 |
| Elongated inventory first | 90.35 / 89.22% | 116 / 116 | 67.94 / 67.23% | 8 / 10 |
| Regional first, then complete | 75.69 / 80.60% | 111 / 109 | 55.42 / 58.04% | 8 / 10 |
| Complete inventory alone | 90.68 / 89.67% | 115 / 115 | 67.92 / 67.16% | 1 / 0 |
| Complete inventory first, then regional | 90.35 / 89.22% | 116 / 116 | 67.94 / 67.23% | 8 / 10 |

Giving the complete inventory priority recovered 98 of 119 and 104 of 125 logical misses without losing any regional hits. The largest increase in photo coverage came from checking elongated parts. The last repair step improved structural Dice from 5.79 / 5.42% to 8.76 / 7.20% without changing logical scores.

Against the existing complete inventory alone, the regional fallback added one logical hit per run. It added 7 / 10 healthy alarms, lowered pooled logical Dice and reduced structural Dice from 13.57 / 13.58%. These results favor keeping the existing inventory alone where it qualifies. The improvement over regional matching comes from the earlier specialized capabilities.

### All five products with inventory priority

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 39.75 / 49.18% | 16.82 / 22.83% | 37.46 / 45.91% |
| Breakfast box | 43.04 / 49.57% | 11.08 / 8.54% | 34.59 / 39.98% |
| Screw bag | 90.35 / 89.22% | 8.76 / 7.20% | 86.22 / 85.29% |
| Pushpins | 21.62 / 18.84% | 0.58 / 0.34% | 19.20 / 17.11% |
| Splicing connectors | 28.32 / 28.88% | 6.30 / 5.27% | 27.30 / 27.54% |

The shared inspector remains unchanged. The next important question is why the count search rejects products with regular fixed arrangements, particularly pushpins. A detector can have a stable total count and still need to learn which individual sites should be occupied.

## Reproduction

The [report](shared_count_route_results.txt) lists the active flag and, for each method, pooled logical Dice, logical touches, structural Dice, physical touches, combined Dice, healthy alarms and mean Dice per logical photo. Change rows give original logical misses, recovered misses, annotated pixels in missed photos, correctly highlighted pixels in those photos, previous hits lost and newly flagged healthy photos. A miss means zero intersection, even if a warning appeared elsewhere. Both seeds use the same test images. Benchmark failures guided development, so this is retrospective.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_count_route_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_count_route_results.txt -
```
