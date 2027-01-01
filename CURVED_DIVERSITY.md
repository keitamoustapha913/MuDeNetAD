# Does a wider range of artificial marks stabilize the detector?

In the [four controlled fits](CURVED_FACTOR.md), changing which mark was drawn on each healthy crop flipped both decisions on breakfast box 069. The detector usually trained on one randomly generated version of each crop. We [prepare four versions](curved_diversity.py) in successive passes through the same list. Each pass independently samples the shape, color, position and presence of the mark.

The model still runs 400 updates with 16 examples each. We keep the original two edit seeds, two training seeds, component discovery and calibration. The first pass matches the original bank. This experiment increases preprocessing cost and memory. It keeps the number of examples consumed by the optimizer at 6,400.

The [audit](curved_diversity_audit.py) recomputes the discovered training crop count and captures the random generator state immediately after network initialization. It replays the 400 minibatch draws for each bank, checking whether every index in the larger bank maps back to the original crop at that step. This depends on the CPU sampling implementation. The model uses no random layers during optimization.

## Reproduction

Use the [ordered product directories](LIVE_INVENTORY.md). The first two audit rows show training seed, crop count and distinct versions sampled from each bank. Each remaining row gives edit seed, training seed, healthy limit, highest healthy test response and alerts with their Dice scores.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 31 37
do
    python -B -m curved_diversity "${roots[1]}" "$seed"
done | cmp - curved_diversity_results.txt
python -B -m curved_diversity_audit "${roots[1]}" curved_diversity_results.txt
python -B -m unittest tests.test_curved_diversity tests.test_curved_factor tests.test_curved_pool tests.test_curved_consensus
```

## Results

The replay confirmed identical underlying crop order for both training seeds on 1,069 crops. In training run 31 the number of distinct examples drawn rose from 1,065 to 3,267. In run 37 it rose from 1,062 to 3,319.

| Edit seed | Training seed | Original Dice on 069 | Four versions | Peak divided by limit with four versions |
|---|---|---:|---:|---:|
| 31 | 31 | 74.90% | 74.12% | 1.029 |
| 31 | 37 | 74.70% | 71.14% | 1.010 |
| 37 | 31 | 0% | 0% | 0.677 |
| 37 | 37 | 0% | 74.86% | 1.039 |

The [expanded banks](curved_diversity_results.txt) recovered box 069 in three of four runs compared with two of four before. The two original successes lost some outline accuracy, and the three successful responses cleared their limits by less than 4%. No run detected any of the other six missed boxes or flagged any of the 102 healthy boxes. This small, retrospective comparison still leaves the detector sensitive to the artificial examples. The larger bank remains experimental.
