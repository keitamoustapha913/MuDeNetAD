# What is left after counting the small parts?

The [part identity model](SHARED_PART_MIX.md) learned that a healthy bag has two pairs of compact parts. A bag with a missing screw could still pass that check. Reviewing large missed regions revealed eleven examples with only one elongated part visible. This made missing material a useful question to investigate before refining the compact part classifier further.

## Learning from healthy photos

The [experiment](normal_parts/shared_residual_sets.py) first covers the compact parts and ignores pixels outside the region learned from healthy bags. Imagine covering the nuts and washers with your fingers. How much textured metal can you still see?

The same compact part discovery and identity checks run on five collections. Only screw bags passed both checks in both runs. The new stage used 96 healthy training bags and 60 healthy validation bags. It keeps existing warnings intact.

1. Measure local brightness changes at four scales. Select the 2,000 strongest locations per training image at the seven-cell scale. Their average sets a rough cutoff for texture.
2. Train a small network to predict which locations exceed that cutoff. Penalize variation in the predicted amount between healthy bags and discourage uncertain predictions.
3. Average predictions across the full image. Measure the lowest healthy average across training and validation. Allow one extra training standard deviation below that minimum.
4. For a shortage, check whether one connected patch contains over two thirds of the cells scoring above 0.5. This reduces broad warnings when two shorter pieces remain visible. A warning highlights the learned enclosure because a freely moving missing object has no fixed position.

The direct comparison uses the rough texture cutoff alone to produce the map, then applies the same calibration and connected patch checks. The minimum and buffered comparisons show what happens before checking connected patches.

## Screw bag results

Pairs show seeds 42 and 7 on the same 341 photos. A hit means at least one predicted pixel overlapped the defect. Pooled Dice gives large defects more weight. The per-photo mean gives each defective photo equal weight.

| Check | Logical Dice | Logical hits of 137 | Mean logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Compact parts only | 78.525 / 77.219% | 48 / 46 | 32.157 / 30.880% | 1.143 / 1.241% | 75.826 / 75.399% |
| Direct texture cutoff | 90.751 / 89.730% | 59 / 57 | 39.680 / 38.403% | 1.143 / 1.241% | 87.976 / 87.854% |
| Neural minimum | 75.661 / 75.967% | 79 / 75 | 40.252 / 38.934% | 1.457 / 1.583% | 72.548 / 73.379% |
| Neural buffered | 86.481 / 86.280% | 64 / 61 | 39.871 / 38.552% | 1.143 / 1.241% | 83.967 / 84.549% |
| Neural with connected patch check | 89.837 / 88.817% | 60 / 58 | 39.702 / 38.425% | 1.143 / 1.241% | 87.118 / 86.979% |

No method raised an alarm on the 122 healthy test bags. The final neural check recovered 12 logical photos per run. The direct cutoff recovered 11 and scored higher on pooled logical and combined Dice in both runs. The evidence supports measuring leftover texture. It gives little reason to prefer the extra network.

A shortage score cannot tell us how many screws remain or distinguish every short screw from a missing one. In the first run a short part triggered a whole-bag prediction. The final check still missed 77 and 79 logical photos and touched only 3 and 2 of 82 physical defects. Separating individual elongated objects and measuring each one would address this ambiguity.

This standalone experiment leaves the shared inspector unchanged. Test masks enter the evaluation after prediction. Reviewing benchmark errors informed the design and hand-selected thresholds, so repeating the experiment checks reproducibility on familiar data. Performance on new products is unknown.

## Reproduction

The [evaluation](normal_parts/shared_residual_sets_report.py) checks the previous compact model scores before reporting the comparisons. The [saved rows](shared_residual_sets_results.txt) list collection, seed, candidate count and method or inactive status. Active rows continue with logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per photo. Dice is in percent.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_residual_sets_report verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
```
