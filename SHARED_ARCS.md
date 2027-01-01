# Learning to recognize a missing section of a part

The [moving component network](SHARED_ROAMING.md) could locate several broken parts. Counting them gave the expected inventory. The important question was whether each part was intact around its center.

## Training with healthy examples

The [arc model](normal_parts/shared_arcs.py) samples 128 directions from each detected center. In a healthy ring, a path from the opening outward usually crosses a bright band of material. To simulate a missing section, we take a brightness profile from the center of another healthy sample, stretch it across the path and blend in up to 35% of the original profile. A small neural classifier learns to distinguish these simulated losses from intact profiles. Only the first 96 healthy training images provide training examples.

The inspector averages the predictions across 17 neighboring directions. It raises a warning when the strongest sector exceeds the maximum from healthy training and validation images. A shorter seven-direction average determines which angles to paint. Two radii estimated from the earlier healthy silhouettes bound the outline. Here they were 13 and 24 pixels.

A separate check measures mean brightness plus its standard deviation near the center. If that score exceeds its healthy maximum, the inspector marks the opening itself. This handles foreign material blocking an opening. Both checks only fill empty predictions.

When two nearby candidates compete for the last inventory position, the model prefers the one with stronger median contrast between the band and the opening. This helped seed 7 on photo 017, where the detector had selected a fragment beside the broken part. Even after the correction only 171 of 697 defective pixels were covered in that run.

## Results

Each pair shows seeds 42 and 7. Both runs recovered 13 previously missed damaged bags. Logical Dice stayed at 92.079 / 91.153% in the final model. Combined Dice reached 91.716 / 90.794%.

| Method | Structural Dice | Mean per damaged photo | Damage hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 67.246 / 66.926% | 34.164 / 33.783% | 37 / 37 | 1 / 1 |
| Low peak brightness | 68.195 / 67.753% | 39.478 / 38.710% | 44 / 44 | 3 / 3 |
| Neural arc classifier | 68.693 / 68.307% | 44.082 / 43.357% | 48 / 49 | 1 / 1 |
| Classifier with opening check | 69.477 / 68.970% | 46.314 / 45.333% | 50 / 50 | 1 / 1 |

The brightness control checks for a sector where even the brightest part of each radial profile is unusually dark. It recovered seven photos but added two healthy warnings. The network recovered 11 / 12 photos without adding healthy warnings. Checking the opening itself improved the outlines on photos 071 and 074. A single correct pixel qualifies as a hit. Both runs still missed every damaged pixel in 32 photos.

The model still assumes approximately circular parts. The sampling geometry, smoothing windows and central brightness check are engineered. The angular classifier learns from simulated losses. Test failures informed the design, so these results need independent validation.

## Reproduction

The [report](normal_parts/shared_arcs_report.py) checks for recurring moving parts in all five collections. Only screw bags qualify. Each run fits the previous inspector again, checks its scores and counts against the [repeating texture study](SHARED_RHYTHM.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows gives the number of radial samples per direction.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_arcs_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_arcs_42.txt) · [Seed 7 report](shared_arcs_7.txt)
