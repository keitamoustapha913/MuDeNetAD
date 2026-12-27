# Finding local damage on a smooth material

The earlier inspector could recognize a fruit and miss a cut in its skin. A second problem was that a normal edge between the fruit and the tray sometimes looked like a defect. We studied these failures because breakfast boxes accounted for 44 of 82 and 45 of 80 complete physical misses across five products.

## How the check works

1. Find recurring coloured regions in normal photographs. Select the region with the least fine detail on average. In these boxes that region contains fruit. The algorithm receives no box coordinates or fruit names.
2. Draw training crops from that region. Leave some unchanged and perturb others with irregular patches of different brightness, colour or texture. A small convolutional network learns to outline the synthetic changes from colour and two levels of detail. We trained on 351 good boxes for 700 batches of 16 crops.
3. Average predictions after rotating the input four ways. Measure local texture and saturation. When nearby brightness changes all point in the same direction, reduce the texture contribution. This helps suppress ordinary smooth edges.
4. Combine the two signals with two different texture weights and average over three window sizes. For each combination use the highest response on 62 normal validation images as the alarm threshold. Follow the connected region around the strongest relative exceedance and add a three-pixel margin.
5. Fill an empty prediction or expand a small prediction below the area of one training crop. Also allow a local prediction to replace a broad material assignment from the [material separation model](DISPERSION.md). Replay identifies these assignments by area, so two different masks of equal size could be confused. Applying the correction indiscriminately damaged large, correct predictions.

## Results on 275 breakfast boxes

Each pair shows seeds 42 and 7. The neural and texture comparisons vary the alarm signal while retaining the same outline calculation.

| Method | Logical Dice | Structural Dice | Mean structural Dice per damaged box | Good-photo alarms |
|---|---:|---:|---:|---:|
| Previous | 87.90 / 88.23% | 85.24 / 85.98% | 35.16 / 33.80% | 2 / 1 |
| Neural alarm | 87.80 / 88.15% | 85.27 / 85.78% | 39.34 / 35.45% | 7 / 3 |
| Texture alarm | 87.90 / 88.23% | 85.24 / 85.98% | 35.16 / 33.80% | 2 / 1 |
| Always replace | 83.10 / 84.56% | 81.45 / 82.16% | 39.53 / 36.54% | 2 / 1 |
| Combined with checks | **88.35 / 88.70%** | **85.70 / 86.40%** | **40.85 / 37.61%** | **2 / 1** |

All 11 changed predictions in the first run and all seven in the second improved individual Dice. Complete physical misses fell to 40 and 42 of 90. Both runs recovered logical photo 044. The earlier warning covered a different compartment with zero overlap. The new warning reached 79.0% and 80.5% Dice. Three logical misses remain in each run.

Repeated training produced identical network weights and identical candidate counts at each seed. The other four products retained their archived predictions. The material route is selected from earlier experiments and currently applies only to breakfast boxes. Crop size, texture weights and replacement rules were chosen with benchmark feedback. Small, subtle defects remain difficult and an independent evaluation is still needed.

## Reproduce

Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.blemish_results
python -m normal_parts.five_product_audit
for seed in 42 7; do
    python -m normal_parts.blemish_check .artifacts/cross/breakfast_box /tmp/blemish "$seed"
done
python -m normal_parts.blemish_results /tmp/blemish
python -m unittest tests.test_blemish tests.test_five_product_audit
```
