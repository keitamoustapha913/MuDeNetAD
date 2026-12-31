# When can a reconstructed rim replace an earlier warning?

The [current replay](ITEM_PEEL.md) missed a chip in the lower edge of breakfast box 001. It outlined just 403 of the 1,217 defective pixels on box 002 and added 589 extra pixels. The edge signal survived preprocessing. An [earlier branch](SITE_RECESS.md) already recovered both shapes, but its correction was absent from this sequence of experiments. Its rule for replacing a warning also required a smaller outline. The existing warning on 002 is smaller than the reconstructed gap.

## Learning the outline and checking its reliability

We refit the earlier masked reconstruction network separately on each collection. It learns to predict hidden sections of healthy outlines using the rest of the product. We compare its proposed missing area with the area inferred from a simple median healthy profile. These estimates share foreground extraction, which can make them fail together.

We simulate a curved notch in each eligible healthy validation photo. Among pairs with some overlap, we measure the median Dice between the two proposals. We then compare the network with the known simulated damage on pairs at or above this median. We allow replacement only if the network averages above 85% Dice on these examples and the new proposals agree at least as closely as the validation median. The 85% criterion is an engineering choice based on the structural goal. A previously empty prediction still accepts the original network warning without a second opinion.

The table reports mean network Dice against the simulated notch on the high-agreement subset, with counts of qualifying images. Validation uses edit seed 17. The audit uses fresh edits on healthy test images with seed 23.

| Collection and training seed | Agreement cutoff | Validation | Audit |
|---|---:|---:|---:|
| Breakfast boxes 42 | 95.37% | 97.09% on 19/62 | 98.05% on 35/102 |
| Breakfast boxes 7 | 95.94% | 96.58% on 14/62 | 98.35% on 25/102 |
| Pushpins 42 | 93.10% | 19.24% on 15/69 | 19.20% on 36/138 |
| Pushpins 7 | 89.38% | 16.99% on 12/69 | 19.19% on 35/138 |

All 60 high-agreement box trials across the two audit runs exceeded 85% Dice. None of the 71 tray trials did. The same photos appear in both runs. These are conditional scores. Across all 102 box simulations, including misses, network Dice averaged 66.51% and 68.79%. Only boxes qualified for replacement. No other product produced a real proposal.

## Changes on real photographs

| Breakfast box | Previous Dice | New Dice, seed 42 | New Dice, seed 7 |
|---|---:|---:|---:|
| 001 | 0% | 86.46% | 87.43% |
| 002 | 36.49% | 92.26% | 92.21% |

On 002, the two estimates agreed by 97.66% and 97.01%. The new masks included 22 and 15 extra pixels respectively. The same two proposals would have been accepted by an unconditional replacement rule on this benchmark. The gains demonstrate the value of the reconstructed edges. They do not establish that the agreement check improves real predictions over unconditional replacement. A separate defect could still be overwritten because the check only asks whether the previous mask is empty. The simulation design and selection rules were informed by benchmark observations. See the [five-product results](FIVE_PRODUCT_PROGRESS.md#reconstructing-damaged-rims).

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.edge_agreement "${roots[@]}" | cmp - normal_parts_edge_agreement_results.json
python -m normal_parts.edge_agreement_results "${roots[@]}"
python -m unittest tests.test_edge_agreement tests.test_site_recess
```

The archive contains both proposals' pixel counts and their mutual Dice. Simulation triples contain mutual Dice, median-profile Dice against the simulated mask and network Dice against that mask. The replay derives replacement eligibility from validation alone and reuses archived counts from earlier stages.
