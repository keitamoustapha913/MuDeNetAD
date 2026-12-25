# When do other parts help predict a missing role?

The [directional inventory experiment](RAY_INVENTORY.md) assigned two roles to landmarks on every product. It flagged 110 and 114 of 138 clean pushpin images. A network trained to split similar parts into two groups can produce a different count in every photograph. Checking that count against a single expected value then creates false alarms.

We tested a narrower question. If we hide one landmark's role, does seeing the roles of the other landmarks help predict it once we know where it is?

## Learning and selection

We refit the landmark and 72-direction networks on each product's normal training set. The signs of the directional network's outputs give provisional binary roles. For each landmark, two small neural classifiers predict its sign. Both see its standardized coordinates. Only the second sees the number of positive signs among the *other* landmarks. The classifiers start with identical weights and train with binary cross-entropy. Both receive the same number of input channels, with the count set to zero for the first classifier.

We measure the reduction in prediction error on normal validation images. Each photograph contributes one paired difference averaged over its landmarks. We use the directional inventory if the mean reduction exceeds two standard errors across photographs. This is a selection heuristic. It does not establish that the discovered roles have a particular semantic meaning.

Otherwise the existing [spatial model](normal_parts/landmark_inventory.py) looks for missing or extra peaks. It learns where landmarks normally appear, checks whether assignments stay stable when a validation image is left out, and draws circles around unmatched positions. If there is no reliable spatial model it returns an empty mask.

We first compared log losses. On screw bags at seed 42, the average reduction was 0.257 with a standard error of 0.156. The rule therefore rejected the relationship and returned empty masks. At seed 7 it accepted the relationship. We then tested the Brier score, the squared difference between the predicted probability and the binary role. A confident mistake costs at most one per landmark. Training and the selection threshold stayed the same. This follow-up was prompted by the first results, so it is exploratory.

## Results on the development benchmark

Pairs show seeds 42 / 7. Mean logical Dice gives each of the 561 logical test images equal weight, including misses. A miss means zero intersection with the annotated defect. A clean alarm means any predicted pixel on one of 575 normal test images. The comparison isolates these two candidate detectors. The full hybrid detector remains unchanged.

| Method | Clean alarms | Logical misses | Mean logical Dice |
|---|---:|---:|---:|
| Always count roles | 230 / 169 | 421 / 421 | 7.94% / 7.73% |
| Only check stable positions | 5 / 15 | 392 / 403 | 13.69% / 12.60% |
| Choose by log loss | 5 / 23 | 392 / 342 | 13.69% / 18.95% |
| Choose by Brier score | 18 / 23 | 329 / 342 | 20.18% / 18.95% |
| Check positions whenever stable, otherwise count roles | 18 / 23 | 329 / 342 | 20.18% / 18.95% |

The Brier comparison selected the same method as the simpler position-first rule in all ten fits. Only screw bags showed a clear benefit from seeing the other roles, with reductions of 0.152 and 0.163 and standard errors of 0.039 and 0.037. Only screw bags lacked stable positions. These data cannot distinguish the two explanations for the successful selection. A stronger control would vary role dependence while keeping position stability unchanged.

| Product | Selected check | Clean alarms | Pooled logical Dice | Mean logical Dice |
|---|---|---:|---:|---:|
| Juice bottle | Positions | 1 / 1 | 33.43% / 31.55% | 26.23% / 24.79% |
| Breakfast box | Positions | 1 / 2 | 20.22% / 17.13% | 13.04% / 9.01% |
| Screw bag | Roles | 13 / 8 | 2.75% / 2.72% | 26.56% / 26.01% |
| Pushpins | Positions | 3 / 10 | 18.17% / 17.71% | 18.15% / 16.85% |
| Splicing connectors | Positions | 0 / 2 | 24.77% / 24.63% | 11.32% / 11.73% |

On pushpins the spatial check reduced clean alarms while reducing logical misses from 48 / 40 to 17 / 18. The benefit there cannot be explained by suppressing all predictions. Even so, the selected masks miss most logical anomalies across the five products. They fall well short of the 80% logical Dice target. This isolated experiment provides no evidence of an improvement over the full detector or of generalization to unseen products.

## Reproduction

The [new archive](normal_parts_ray_context_results.json) contains validation counts, paired losses and nonempty spatial mask counts. The replay uses the [existing 72-direction results](normal_parts_ray_inventory_results.json) for the other candidate and for ground-truth sizes. It checks the refitted training target and validation agreement against that archive. These checks do not prove that every refitted role is identical. The [earlier instructions](RAY_INVENTORY.md) describe how to regenerate those candidate masks.

Run from the repository root in the vision environment with the five datasets unpacked.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.ray_context_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.ray_context_results "$out" | cmp - normal_parts_ray_context_results.json
python -m normal_parts.ray_context_results
python -m unittest tests.test_ray_context tests.test_ray_inventory tests.test_cell_totals tests.test_axis_balance tests.test_set_balance
```
