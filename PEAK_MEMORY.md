# Do normal images contain similar unusual patches at other positions?

The [counterpart comparison](PEAK_COUNTERPART.md) looked at the entire current image or a single location in all normal images. It still flagged five healthy products. Here we search across both photographs and locations, restricting the search to patches around strong peaks on normal products.

The [experiment](peak_memory_check.py) learns separately on each collection using the same algorithm. Each normal training photograph contributes its eight strongest position peaks relative to the remaining normal photos. A convolutional network practices distinguishing these 11 by 11 tile patches from copies with simulated damage. The synthetic training examples stay fixed and the two fits use different initializations and minibatches. We store the 144 activations before the last classifier layer for each original training patch. A control stores only its 363 raw brightness and color values.

For each query peak, [the search](peak_memory.py) multiplies the position response by Euclidean distance to the closest training peak in the chosen representation. The same normal validation and position thresholds apply as in the counterpart experiment, with each distance score calibrated separately. The network also receives normal appearance statistics and standardized differences. A comparison with raw color alone therefore cannot isolate the effect of training.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m peak_memory_check "${roots[4]}" "${roots[3]}" "${roots[@]:0:3}" | cmp - peak_memory_results.txt
python -B -m peak_discriminator_audit --memory peak_memory_results.txt paired_fresh_{42,7}.txt
python -B -m unittest tests.test_peak_memory tests.test_peak_counterpart tests.test_peak_discriminator tests.test_peak_transfer
```

## Results

The [saved measurements](peak_memory_results.txt) cover all 593 candidate photographs. Each pair below gives the result on the original seed 42 and 7 inspector exports, respectively. The neural seed labels refer to the patch classifier alone.

| Memory | Healthy alerts | Additional overlaps | Pooled physical Dice | Pooled targets passed |
|---|---:|---:|---:|---:|
| Original inspector | 0 | 0 | 88.579 / 88.600 | 15 / 15 |
| Raw patches | 6 | 1 | 88.295 / 88.315 | 15 / 15 |
| Neural seed 42 | 7 | 1 | 88.214 / 88.234 | 14 / 15 |
| Neural seed 7 | 3 | 0 | 88.436 / 88.457 | 14 / 15 |

Raw memory and the first neural fit retained connector 044. The second neural fit rejected it. Neither neural fit improved on the combination of five healthy alerts and one recovered overlap from searching the same image. All three memories lowered pooled physical Dice. We left the detector unchanged. These comparisons test a veto on the position alarm. Missing defects that never generated an eligible peak require a different source of candidates.
