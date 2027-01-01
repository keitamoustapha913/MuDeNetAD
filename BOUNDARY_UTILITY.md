# Learning when to keep the original outline

The [interior check](BOUNDARY_SUPPORT.md) protected small warnings by measuring how much of a predicted region lay beyond the editable band. It used a manually chosen majority rule. The [decision network](boundary_utility.py) instead estimates whether an entire proposed trim is worth accepting.

We reuse the three-source classifier trained on normal bottle, box and bag crops. We simulate 24 marks on each of 32 additional healthy validation photographs per source collection. The 2,304 simulations per seed include some unchanged healthy patches. The classifier proposes edits using the same 0.05 membership limit as before. Only proposals that remove pixels enter decision training.

The network receives eight measurements. Two describe the fraction of the prompt near the boundary and the fraction removed. Three measure color variation in the retained pixels, removed pixels and neighboring exterior. The remaining three compare the mean colors of those regions in pairs. A small neural classifier learns the sign of the change in Dice, with each example weighted by the magnitude of the change. The score reflects weighted outcomes and is not a calibrated probability.

At inspection we compare accepting all proposals, accepting scores above 0.5 and accepting scores above 0.9. The original boundary classifier, proposed trim threshold and initial inspection masks are fixed. Both target collections are excluded from training the two boundary networks. The upstream inspector still fits normal target photographs. Development used benchmark feedback. The validation photographs used here are training data for this additional decision model.

## Reproduction

Use the [same five directories and two verified archives](BOUNDARY_TRANSFER.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m boundary_utility_check "$seed" "${roots[@]}" --archives .artifacts/five/completion-42-{4,3}.xz
done | cmp - boundary_utility_results.txt
python -B -m unittest tests.test_boundary_utility tests.test_boundary_support tests.test_boundary_transfer tests.test_boundary_affinity tests.test_completion_compare
```

## Results on real predictions

Of 623 proposed edits on simulated training examples at seed 42, 550 helped and 73 hurt. At seed 7 the counts were 572 and 56 out of 628. The beneficial fraction of 88–91% was much higher than the 23–32% observed on changed physical pushpin photographs. A decision trained on these simulations faces a different mix of errors at inspection.

The [results](boundary_utility_results.txt) reproduced all unguarded reference scores. Each pair shows seeds 42 and 7.

| Physical Dice | Original inspector | Always trim | Score above 0.5 | Score above 0.9 |
|---|---:|---:|---:|---:|
| Connectors pooled | 89.383 | 89.612 / 89.596 | 89.610 / 89.597 | 89.580 / 89.593 |
| Connectors mean | 73.411 | 73.573 / 73.551 | 73.569 / 73.552 | 73.602 / 73.563 |
| Pushpins pooled | 85.163 | 84.733 / 84.802 | 84.733 / 84.802 | 84.740 / 84.796 |
| Pushpins mean | 80.648 | 80.054 / 80.199 | 80.054 / 80.199 | 80.066 / 80.196 |

At 0.9 the decision network reduced connector physical regressions from 9 to 4 and from 12 to 7. It still accepted 27 of 30 and 25 of 25 harmful pushpin edits. Both fits fell below the 85% pushpin target. The original inspector remains unchanged.
