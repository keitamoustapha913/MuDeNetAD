# What is left after accounting for the visible parts?

A bag can contain both expected pairs of small parts and still be missing a screw. The [moving template study](SHARED_MOBILE_TEMPLATES.md) found the four small parts but had no way to detect what else belonged in the bag. Eleven missed logical photos had annotations covering more than a tenth of the image. All eleven still had the expected compact inventory.

We tested whether the amount of visible material outside the strongest matches could reveal a shortage. **The new check recovered 16 and 15 logical misses, including those eleven large ones, without adding healthy alarms.** These results are for the experimental inventory detector alone. The main inspector stays unchanged.

## Learning the amount of material

Imagine covering the four small parts in each healthy photograph. In the remaining space the long parts change position and angle, but the amount of fine texture they contribute can stay similar.

1. Run the existing mobile template search. It accepted only screw bags across the five products. Cover the top matches using the discovered count and template radius. This step uses match rank even if the neural classifier later rejects a candidate.
2. Count the remaining pixels above different levels of brightness, fine texture, local contrast and brightness relative to the average healthy photo. Measure each at three distances from the boundary to reduce sensitivity to the packaging.
3. Keep measurements whose average pixel count exceeds the squared template radius and falls below 10% of the estimated container area. This left 214 measurements. Divide each by its average across the 360 healthy training photos.
4. Learn a weighted average that changes as little as possible across those photos. Positive weights sum to one so the model cannot return zero everywhere. The standard deviation fell from 0.158 with equal weights and 0.112 with the most stable single measurement to 0.093 with learned weights.
5. Trigger only below the smallest score across the training photos and 60 healthy validation photos. If the inventory detector already made a prediction, preserve it. Otherwise mark the estimated available space.

This additional model is a learned weighted sum of engineered measurements. It does not identify a screw or infer its exact missing location. Both seeds use the same material score and threshold. The preceding neural classifier varies between runs.

## Test on 341 bags

Each pair shows seeds 42 and 7. Pooled Dice includes false positives on healthy photos. The per-photo mean gives each of the 137 logical defects equal weight. A hit requires at least one correct pixel.

| Standalone check | Logical hits | Pooled logical Dice | Mean logical Dice | Combined Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|---:|
| Previous inventory | 50 / 50 | 80.188 / 76.503% | 31.917 / 30.879% | 73.470 / 68.583% | 0 / 4 |
| Best single measurement by training stability | 71 / 72 | 83.294 / 83.092% | 39.925 / 40.274% | 77.659 / 76.183% | 2 / 6 |
| Equal weighting | 56 / 56 | 87.544 / 84.155% | 36.131 / 35.093% | 80.637 / 75.943% | 0 / 4 |
| Learned weighting | 66 / 65 | 88.628 / 88.266% | 39.781 / 39.414% | 82.260 / 80.341% | 0 / 4 |
| Learned weighting with confidence filter | 62 / 63 | 86.707 / 87.689% | 37.901 / 38.558% | 81.876 / 82.048% | 0 / 0 |

The single measurement found more logical defects and had slightly better mean logical Dice. It also added two healthy alarms per run. Learned weighting gave the strongest pooled logical Dice. It left structural Dice at 0.632 / 0.671%. This check still misses more than half of the logical defects and is unsuitable for inspecting physical damage on its own.

Three extra part predictions and one uncertain type assignment caused the four healthy alarms in seed 7. The confidence filter requires a raw neural score of at least one for each extra-count candidate or an absolute type score of at least one for each item in a substitution. It lets the material check retry rejected warnings. This filter removed all four alarms but worsened four logical outlines per run compared with the previous inventory. The cutoff is a retrospective design choice. We keep it as a comparison.

Some newly detected small defects received a broad warning across the bag. The next limitation is distinguishing a missing item from a shorter or damaged item and learning where the remaining material ends. Benchmark feedback informed development. The four inactive categories supply no evidence that the measurement transfers to other products.

## Reproduce

From the repository root with the five datasets unpacked, run

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_remainder_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_remainder.txt -
```

The [report](shared_mobile_remainder.txt) first lists measurement count, training standard deviation and minimum healthy score. Each test row lists product, seed, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean logical Dice. Scores are percentages. A repeat fit on cached grayscale photos with annotation pixels counted on the prediction grid reproduced all ten test rows and all three calibration rows.
