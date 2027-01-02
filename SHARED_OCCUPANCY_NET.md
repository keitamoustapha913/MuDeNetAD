# How can the inspector distinguish a shiny part from a reflection?

When a part is missing, we highlight where it could have been. The [previous review](SHARED_FREE_SPACE.md) excluded bright objects from this area. That can leave holes in the warning wherever the plastic reflects light. A dark patch on a metal screw can create the opposite mistake.

We tested this explanation on 60 healthy validation bags. We added a smooth band of light at a random angle and location without moving any objects. On average, the old occupancy estimate changed by **16,914 pixels**. The new one changed by **443 / 485 pixels** in runs 42 and 7. These counts measure stability. They cannot establish that the outlines are correct.

## How the network learns

1. Run the existing enclosure check on all five collections. Only screw bags qualified. Use the first 96 healthy training photos to learn how much local contrast separates sharp edges from smooth areas. Otsu's method chooses the cutoff.
2. Keep sharp edges near bright changes from the normal view and fill enclosed regions. These rough examples teach the network which pixels belong to objects. They require no hand-drawn part masks.
3. Train a small convolutional network on local contrast and fine texture in each image and in the healthy reference. A constant shift in brightness cancels from these measurements unless the image clips. The network gets no absolute brightness channel.
4. Use the network's coarse prediction to choose nearby edges in the original photograph. Close gaps and fill the outlines using the width of the discovered template. Exclude these occupied areas from the existing package warning.

We retain the [previous eligibility check](SHARED_FREE_SPACE.md). If there is no useful prediction of occupied or free space, keep the earlier warning. The network learned where to look for parts. The training examples, edge processing, frame alignment and warning selection still rely on designed rules.

## What each step contributed

Each pair gives seeds 42 and 7, in percent. Pooled scores include healthy false alarms. Mean scores give each of the 137 logically defective photos equal weight.

| Occupancy method | Pooled logical Dice | Mean logical Dice | Combined Dice |
|---|---:|---:|---:|
| Previous brightness check | 95.623 / 95.639 | 86.578 / 87.039 | 95.424 / 95.442 |
| Sharp edges only | 96.090 / 96.107 | 86.751 / 87.212 | 95.880 / 95.898 |
| Rough examples used for training | 96.214 / 96.231 | 86.794 / 87.256 | 96.004 / 96.022 |
| Network alone | 95.906 / 95.873 | 86.680 / 87.123 | 95.702 / 95.672 |
| **Edges selected by the network** | **96.331 / 96.393** | **86.837 / 87.315** | **96.117 / 96.180** |

Much of the gain comes from using edges. The network can ignore unrelated edges and use local context to retain darker parts. Its raw prediction loses boundary detail at quarter resolution. Combining both gave the highest overlap. Edges alone were more stable under simulated glare, changing by only 284 pixels on average.

An independent pixel count found **48,554 / 50,785 additional correct pixels** and **50,762 / 54,980 fewer incorrect pixels**. Among 48 changed logical masks, 44 / 45 improved and 4 / 3 got worse. The largest declines were 0.348 points on photo 074 and 0.301 on 131. Photo 065 rose from 95.01% to 97.98 / 98.00%. Every physical and healthy mask was unchanged.

These are retrospective results. Benchmark observations informed the choice of contrast features and the comparison of edge widths and network thresholds. A synthetic light band cannot represent every real reflection. The previous detector already overlapped all 137 logical defects. This experiment improves outline quality without finding any additional defective products.

## Reproduction

We refit the new review and network using both seeds, with cached input predictions from the inspector preceding the free space review. For a full rebuild including the earlier inspector, use the dataset roots in this order.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_occupancy_net_report \
    "$seed" ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

[Run 42](shared_occupancy_net_42.txt) and [run 7](shared_occupancy_net_7.txt) give seed, collection and method. Glare rows give the mean occupied area before and after the light change and the number of pixels that switched inside the learned enclosure. The light band uses twice the template width as its standard deviation and twice the brightness cutoff as its peak. Both runs use the same positions and angles. Test rows give logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms, mean structural Dice, changed masks, mean logical Dice, improvements and regressions relative to the previous review. The selected method is called `joint`.

Repeated training reproduced all 341 saved bag masks exactly for each seed. The other four collections failed the enclosure eligibility check and retain their previous scores.
