# Can one network finish a partial warning?

The [paired error analysis](PHYSICAL_HEADROOM.md) found the most room for improving incomplete outlines on breakfast boxes and connectors. This is an experimental second pass. Its input is a color photograph and an existing binary warning. Empty warnings remain empty.

## Training and controls

For each seed we sample six crops from each of 64 normal training photos per product. One convolutional network trains on the five collections together. We paint a translucent ellipse or shift the colors within it. We supply the whole ellipse, an eroded interior or a portion cut by a random line. The objective asks which pixels outside the supplied region belong to the same simulated mark. Some complete examples teach the network to leave the region alone. The network receives the mask and colors relative to the average color inside it. It receives no product names or absolute coordinates.

At inspection we scale a square crop to 40 by 40. Its side is 3.5 times the square root of the warning area, with a minimum of 16 pixels. We skip oversized and dispersed warnings. The two neural variants add connected pixels at probability thresholds of 0.5 and 0.9. The widening control dilates by roughly one crop pixel at the original scale. These parameters and simulated shapes are engineering choices.

The simulation uses the same fixed random draws for validation across training seeds. Each collection supplies 120 examples from 20 healthy validation photos. A complete prompt measures unnecessary growth. The partial group measures completion, including any skipped crops. Simulated marks have cleaner prompts than real predictions. This study cannot establish the real defect scores by itself.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md) and [paired checkpoints](PAIRED_LIVE.md). Each mask export reruns one product, checks all original pixel triples and saves a compressed local archive. The second pass verifies every prior again. The audit prints logical, physical and combined pairs of pooled and mean Dice, then counts declines and gains.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest tests.test_completion_net tests.test_physical_headroom
for seed in 42 7; do
  python -B -m completion_check "$seed" "${roots[@]}"
done
for i in 4 1; do
  python -B -m completion_masks .artifacts/five/live-both-42 42 "$i" ".artifacts/five/completion-42-$i.xz" "${roots[@]}"
done
python -B -m completion_check 42 "${roots[@]}" --archives .artifacts/five/completion-42-{4,1}.xz | python -B -m completion_audit
```

## Simulated completion

Each run used the same 455 partial prompts and 145 complete prompts across five collections. The [per-product results](completion_simulated.txt) use identical ellipse and cut parameters for corresponding examples across products, so the geometry-only baselines agree. The numbers below are mean Dice percentages.

| Starting region | Seed | Unchanged | Widen | Network at 0.5 | Network at 0.9 |
|---|---:|---:|---:|---:|---:|
| Partial | 42 | 70.66 | 73.71 | 84.71 | 79.20 |
| Partial | 7 | 70.66 | 73.71 | 84.54 | 70.66 |
| Complete | 42 | 100 | 97.14 | 98.23 | 99.78 |
| Complete | 7 | 100 | 97.14 | 98.39 | 100 |

The 0.5 threshold beat simple widening on partial prompts in all five collections for both seeds, with some unnecessary growth on complete prompts. The 0.9 threshold gave no improvement at seed 7. These simulations reuse a single family of shapes, so geometry alone may explain part of the gain. The network remains outside the integrated inspector.
