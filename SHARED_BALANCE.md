# Learning how many of each kind belong together

Four missed breakfast boxes contained the expected total of three pieces of fruit. One had two pieces of the less common kind. Three had only the more common kind. An inspector counting all fruit together would see three in every case.

## What the network discovers

The [surface detector](SHARED_INJURY.md) already finds recurring items and extracts a crop of each one. We give a small neural network the mean and variation of color and fine texture from the middle of each crop. It produces one number between zero and one per item. The same network handles every item without knowing its position or the product name.

The training exercise rewards two things. The outputs should vary between individual items, and their sum should stay stable between healthy photographs. The loss is the variance of the sums minus half the variance of individual outputs. The second term discourages giving every item the same answer. The inputs receive small random perturbations during training.

The network has a **binary grouping assumption**. We did not supply the desired counts, item names or order. The existing detector inferred three recurring items. The new network found a two-to-one grouping in all 351 healthy training and 62 healthy validation boxes. Seed 42 assigned the high output to two items. Seed 7 assigned it to one. Reversing the labels leaves the same count rule. The experiment demonstrates a recurring visual grouping. It does not establish semantic fruit recognition.

## How we tested the relationship

* Shuffling the same 1,053 training crops between boxes destroyed the useful split. Both networks assigned every crop to a single group, including on the intact validation boxes. We reject such constant solutions.
* On intact groups we require a consistent nontrivial count on both healthy splits. We abstain if any item's output is closer to the decision boundary than any healthy reference. Without this check one additional healthy box received a large warning in each run, bringing seed 7 structural Dice down to 84.720%.
* A count mismatch identifies which group has too many members. We assign each pixel of the learned region to its closest detected center and highlight all members of that group. We cannot tell which individual member should be removed. On photo 054 this covered 40,109 annotated pixels with a 46,111-pixel warning. The other three cases implicated the whole group.

## Results

Each pair shows seeds 42 and 7. Both runs recovered photos 054, 055, 064 and 066. Only empty predictions were reconsidered. No existing warning, healthy prediction or physical damage prediction changed.

| Breakfast box method | Logical hits of 83 | Pooled logical Dice | Mean logical Dice per photo |
|---|---:|---:|---:|
| Previous | 78 / 78 | 82.037 / 82.068% | 75.275 / 74.849% |
| Warn on the whole region | 82 / 82 | 84.867 / 84.939% | 79.305 / 78.879% |
| Warn on the excess group | 82 / 82 | 85.090 / 85.166% | 79.507 / 79.081% |

Only breakfast boxes met the item discovery and confidence requirements among the five products. The grouping objective is shared, but its transfer to other collections remains unproven. The feature choice, two-group assumption, eligibility checks and nearest-center masks are engineered. We investigated these examples after reviewing test misses. A blind evaluation remains necessary.

## Reproduce

The report reads the archives. Pass the breakfast box root to regenerate them. The check refits this stage across five products and repeats the shuffled control. The optional live runner refits the full stack separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_balance_report
for seed in 42 7
do
  python -B -m normal_parts.shared_balance_check "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_balance_live .artifacts/cross/breakfast_box "$seed"
done
python -B -m unittest tests.test_shared_balance
```
