# Which part of training changes the decision?

The [three-network study](CURVED_POOL.md) found an alarm on box 069 with seed 31 and a much weaker response with seed 37. Both used the same component crops. Each seed changed the simulated marks, initial weights and order of training examples together.

We [crossed two independent sources of randomness](curved_factor.py). The edit seed controls which artificial marks are drawn on the healthy training crops. The training seed controls network initialization and minibatch sampling. All four combinations use the same discovery fit with seed 31. Each uses the maximum response across healthy training and validation crops as its alarm limit. We retain those two maxima separately and also measure the largest response among the 102 healthy test boxes. The latter is diagnostic only.

The [audit](curved_factor_audit.py) checks that the original two combinations reproduce the previous calibration, maximum healthy test ratio and all seven defective box scores and pixel counts. Each crossed run also checks its own limit against its warning decisions.

## Reproduction

From the vision environment with the [ordered product roots](LIVE_INVENTORY.md), run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 31 37
do
    python -B -m curved_factor "${roots[1]}" "$seed"
done | cmp - curved_factor_results.txt
python -B -m curved_factor_audit curved_factor_results.txt
python -B -m unittest tests.test_curved_factor tests.test_curved_pool tests.test_curved_consensus
```

## Results on the same 109 boxes

| Edit seed | Training seed | Training maximum | Validation maximum | Healthy test maximum | Box 069 | Alarm |
|---|---|---:|---:|---:|---:|---|
| 31 | 31 | 0.447 | 0.157 | 0.401 | 0.479 | Yes |
| 31 | 37 | 0.501 | 0.366 | 0.387 | 0.590 | Yes |
| 37 | 31 | 0.388 | 0.126 | 0.295 | 0.332 | No |
| 37 | 37 | 0.376 | 0.090 | 0.322 | 0.180 | No |

Both matched controls reproduced the [previous measurements](curved_pool_31.txt). Changing only the edit seed flipped the decision at both training seeds. Changing only the training seed affected confidence but left each decision unchanged. With edit seed 31 the networks localized 722 and 710 correct pixels. No other warning appeared. The training maximum set all four limits. Using the validation maximum alone would trigger at least one healthy test alarm in every run.

The [results](curved_factor_results.txt) isolate a weakness in this specific comparison. Each healthy crop receives just one synthetic example, reused throughout training. A different draw can change the decision even when component discovery and training order stay fixed. This is evidence from two edit draws and one recovered defect. It does not establish that the same factor dominates elsewhere.

The [training diversity comparison](CURVED_DIVERSITY.md) repeated all four settings with four versions per crop and the same number of updates. It recovered one additional run, with some loss of outline precision on the two earlier successes.
