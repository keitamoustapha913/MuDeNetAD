# Learning how a small patch fits its surroundings

The [previous shared inspector](SHARED_FILAMENTS.md) missed every damaged pixel on 33 and 42 of 90 breakfast boxes. This was the highest number of complete physical misses among the five products in both runs. We first checked whether the discovered items even included the missed damage.

## Learning without real damage labels

Think of cutting a tiny piece from a photo of a healthy box and pasting it onto a piece of fruit. The borrowed patch might have a familiar color but a completely different texture. Because we placed it ourselves, we know which pixels changed.

The [new inspector](normal_parts/shared_surface_swap.py) uses the existing neural material regions and repeated item detector. It learns the following from the first 96 healthy training photos.

1. Collect 288 automatically located item crops and eight random donor crops per photo. The donor crops can come from anywhere in the same product collection.
2. Paste an irregular piece of a donor crop onto an item. Half the time, adjust its average color to match the original area. Train a convolutional network on 350 batches of 12 edits. It receives color and local contrast and produces a 40 by 40 score map.
3. Score each item in four orientations and rotate the maps back before averaging. For each automatically learned item group, estimate the usual score and its spread at each position. This lets a feature that often occurs at one location carry less weight there.
4. Set separate limits for each group from healthy training and validation crops. Only inspect photos where the earlier model drew no outline. An existing warning always stays intact.

The same eligibility screen runs on all five healthy collections. Only breakfast boxes qualify. This still depends on the earlier detector finding a stable inventory. No product names or hand-drawn fruit coordinates enter the new network.

## Comparing decisions

The raw check averages scores over a three by three neighborhood. The wide check uses seven by seven. The relative check subtracts the typical score at each position before averaging. The scaled check also divides by the usual spread with a floor of 0.5. Each must beat its own highest healthy response. Agreement requires the wide and scaled checks to pass at the same location. The strong control raises the wide threshold by 25% of its magnitude.

After a check passes, follow connected positive three by three responses that contain at least one accepted location. The synthetic edits, spatial scales, score limits and rule for combining predictions were designed by hand.

## Results on 275 breakfast boxes

The first run had 33 complete structural misses, all with blank predictions. The second had 42, including 37 blank predictions and five warnings in the wrong place. In each run, 26 blank predictions had annotated damage inside at least one discovered crop. Crop coverage alone does not guarantee a useful outline.

Pairs show training seeds 42 and 7. A hit means at least one correct pixel. Mean structural Dice gives each damaged photo equal weight.

| Check | Physical hits of 90 | Healthy alarms of 102 | Structural Dice | Mean structural Dice |
|---|---:|---:|---:|---:|
| Previous inspector | 57 / 48 | 1 / 3 | 87.736 / 87.079% | 47.905 / 41.172% |
| Raw | 61 / 53 | 4 / 4 | 87.496 / 87.179% | 50.329 / 45.113% |
| Wide | 62 / 53 | 3 / 4 | 87.461 / 87.179% | 50.522 / 45.113% |
| Relative | 59 / 52 | 1 / 7 | 87.779 / 87.083% | 49.479 / 44.402% |
| Scaled | 61 / 51 | 3 / 10 | 87.599 / 86.986% | 50.509 / 43.477% |
| Strong | 60 / 52 | 1 / 4 | 87.772 / 87.171% | 50.117 / 44.402% |
| **Agreement** | **60 / 51** | **1 / 3** | **87.772 / 87.158%** | **50.117 / 43.477%** |

We selected agreement because it improved both pooled and mean structural Dice in both runs without adding healthy alarms. It recovered photos 053 and 064 in both runs, plus 057 in the first and 068 in the second. Wide found two more per run at the cost of additional healthy alarms. An initial trial using only validation maxima raised healthy alarms to 11 in the first run with the raw check. The table uses both healthy splits.

Logical Dice stayed at 86.107% in the first run and rose from 84.692% to 84.746% in the second. Logical hits were 76 / 78 of 83. A local warning can overlap a misplaced object without learning the actual rule for placement. Combined Dice rose from 86.506 / 85.301% to 86.515 / 85.362%.

The model still misses 30 / 39 damaged boxes. It cannot repair the five misplaced warnings in the second run because only blank predictions are eligible. We used feedback from benchmark failures and compared several decision rules on these photos. Independent evaluation is still needed.

## Reproduction

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_surface_swap_report "$seed" \
    /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
```

The [report](normal_parts/shared_surface_swap_report.py) checks the previous inspector against the earlier archived scores. We regenerated its breakfast box predictions once per seed and replayed those masks while testing the new network. A separate training and scoring pass on saved item crops reproduced the agreement scores. Four ineligible products retain archived results.

The [seed 42](shared_surface_swap_42.txt) and [seed 7](shared_surface_swap_7.txt) reports list logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Evaluated rows add mean structural Dice and the number of damaged photos with nonempty but entirely misplaced warnings. Missed rows list earlier complete misses, blank predictions among them and blank predictions with damage inside a crop.
