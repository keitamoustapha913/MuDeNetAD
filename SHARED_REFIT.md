# Estimating the angle of a broken component

The [native resolution tip study](SHARED_RIDGE.md) recovered six misses. It relied on an intact colored body. When part of the body and the entire narrow extension broke off together, the older [fragment model](SHARED_FRAGMENTS.md) still drew a thin, sometimes disconnected extension. On damaged photo 004 its center line was about three pixels away from the annotated line. That displacement matters when the whole line is only about four pixels wide.

## What changed

We select one middle-sized component from each healthy training photo and align these components at native resolution. A larger crop preserves the full length. The 65th percentile of contrast and brightness keeps regions that shift slightly between aligned examples. We reuse the healthy body's contrast threshold and extension brightness threshold.

For a fragment missing the extension side, we start from its earlier pose. We rotate around the center of the surviving material in half-degree steps up to eight degrees either way. At each angle we compare the observation to every possible straight cut through the healthy body. Cumulative sums give normalized similarity for all cuts at once. The best match predicts the missing portion of the body and its extension. We restrict the result to the learned compartment plus a margin derived from typical body area.

The fixed control keeps the original angle while fitting the cut. The decoder control uses the refined angle and trains a neural network on simulated cuts in the larger healthy crops. Its predictions were less accurate overall than directly projecting the healthy shape. The deployed wrapper omits that additional training. This experiment still depends on engineered matching and assumes a single dominant break.

## Results

Six damage photos changed per run. On 004 the first run went from 298 incorrect pixels to 143. On 018 the compartment restriction helped remove an extension drawn through a divider. On 019 the change made the first run worse, from 194 incorrect pixels to 240. Both runs still overlapped 77 of 81 damaged photos and kept all healthy and logical predictions. These measurements reflect retrospective development on the same benchmark.

Each pair lists seeds 42 and 7. The two controls isolate the effect of refining the angle and replacing neural completion with the healthy silhouette.

| Method | Structural Dice | Mean Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 83.279 / 83.485% | 75.444 / 75.617% | 86.682 / 86.779% |
| Original angle | 83.793 / 84.010% | 76.095 / 76.295% | 86.689 / 86.786% |
| Refined angle and decoder | 83.637 / 84.012% | 75.752 / 76.106% | 86.687 / 86.786% |
| Refined angle and silhouette | 84.183 / 84.400% | 76.424 / 76.623% | 86.695 / 86.792% |

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_refit_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_refit_42.txt) · [Seed 7 report](shared_refit_7.txt)
