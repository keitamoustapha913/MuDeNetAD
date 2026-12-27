# Learning how far a product normally extends

The standalone inspector missed or only partly marked scenes where two connectors were unusually close together. Counting parts alone cannot distinguish two correctly spaced ends from two ends placed side by side. Connectors accounted for 5.28 million and 4.81 million incorrectly classified pixels on logical photos in the two runs, among the largest sources of error.

## What the model learns

For each collection, a small neural network sees colors from normal photos and predicts whether they came from the interior or the outer edge. It receives no coordinates at inference. The same training procedure runs on all five collections. The network weights are fitted separately for each collection.

We keep the part of each interior probability above 0.9 as a weight. We measure the distance between the 5th and 95th percentiles of this weight along each axis and sum the weights. We divide each measurement by its minimum across normal training and validation photos. A zero minimum disables that measurement.

The selective rule flags the whole scene if less than 10% of the normal minimum weight remains, or if either span falls below 75% of its normal minimum while at least 75% of the normal minimum weight remains. Otherwise the [previous inspector](MOTIF_PRESENCE.md) decides. These cutoffs, the edge sampling rule and the whole-frame response are hand-designed. The experiment used benchmark feedback.

## Results on 1,568 photos

| Training seed | Before, logical Dice | Near-empty only | Reduced span only | Selective | Combined Dice before → selective |
|---|---:|---:|---:|---:|---:|
| 42 | 46.01% | 46.74% | 51.34% | 52.32% | 41.01% → 46.76% |
| 7 | 47.00% | 47.98% | 53.93% | 54.65% | 42.31% → 49.32% |

Span alone expanded six breakfast-box predictions unnecessarily in each run. The selective rule changed only 14 connector predictions per run. Directly reloading their annotations confirmed that all 204,800 pixels were marked in each photo. These included two empty scenes and twelve short assemblies. Connector logical Dice rose from 37.07% to 65.85% and from 33.41% to 70.54%. Repeating both connector fits reproduced the measurement files byte for byte.

Only three and four complete logical misses were recovered respectively. Mean logical Dice per photo across all products rose from 21.71% to 23.00% and from 21.73% to 23.26%. Structural Dice remained 4.23% and 5.63%. Good-photo alarms stayed at 37 and 44. Large whole-frame annotations explain the much greater change in pooled scores. A background change could trigger the same response. Blind evaluation and finer localization remain open.

## Reproduction

The first command reads saved measurements. The loop retrains this stage and the final command replays earlier predictions and regenerates the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.learned_spread_results
python -m unittest tests.test_learned_spread tests.test_motif_presence tests.test_object_partition tests.test_object_quantity
out=$(mktemp -d)
for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins} ~/Downloads/juice_bottle
do
  python -m normal_parts.learned_spread_check "$root" "$out"
done
python -m normal_parts.learned_spread_results "$out"
```
