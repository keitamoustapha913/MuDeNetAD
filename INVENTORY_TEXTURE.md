# Finding extra objects among moving parts

A bag can contain every expected part and still have something extra inside. When the [shape inspector](MASKED_OUTLINE.md) returns an empty mask, the new inspector looks for texture left after accounting for the expected parts.

On normal training photographs the inventory model aligns elongated parts and projects their learned outlines back into each photograph. A segmentation network learns from these approximate masks. At evaluation time it can mark familiar shapes even when the alignment is imperfect. We also exclude compact parts around their detected centers. The search stays inside the region common to normal validation photographs.

We compared direct projections, neural segmentation and their union. For each, we tried two contrast cutoffs from normal validation images, two ways to fill gaps and three ways to combine the result with existing predictions. The selected method uses the 99th percentile cutoff, requires the strongest remaining region to exceed its maximum normal validation score, then fills its convex hull. It preserves any existing alarm.

| Seed | Structural Dice before → after | Mean per damaged image | Complete misses out of 82 | Logical Dice | Combined Dice | Good bags flagged |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 59.09 → 64.32% | 39.16 → 46.63% | 38 → 29 | 96.54% | 95.93% | 6 |
| 7 | 60.59 → 64.20% | 38.89 → 45.32% | 35 → 28 | 96.30% | 95.58% | 6 |

With the same cutoff and filling method, direct projections reached 61.80% and 61.17%. The network helped in both runs. The 85% structural target remains unmet. The comparison uses stored counts for previous stages and benchmark feedback for selection. Fresh integrated fits reproduced the selected route and all three per-image pixel counts on 341 photographs at each seed. This comparison does not establish pixel-for-pixel identity.

## Reproduce

Run from the repository root with the preprocessed screw-bag data. The selected entry is `fallback_neural_0`.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.inventory_texture_check .artifacts/cross/screw_bag "$seed" "$out"
done
python -m normal_parts.inventory_texture_results "$out" | cmp - <(xz -dc normal_parts_inventory_texture_results.json.xz)
python -m normal_parts.inventory_texture_results
python -m unittest tests.test_inventory_texture
```

Use `TextureInspector.learn(train, val, seed).predict(image)` from `normal_parts.texture_inspector` for inference. The existing route selection activates the extra network only for moving inventories with the required learned supports.

Verify the fresh integrated counts with `python -m normal_parts.inventory_texture_results --live normal_parts_texture_live.json.xz`. To regenerate each raw record in a fresh output directory, run `python -m normal_parts.repeated_inspector_check "$seed" .artifacts/cross/screw_bag "$out" --texture` for seeds 42 and 7. The compressed archive maps seed strings to dictionaries keyed by product name.
