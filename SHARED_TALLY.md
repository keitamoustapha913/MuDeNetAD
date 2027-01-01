# Learning how a change affects the surrounding composition

The [frozen spatial model](SHARED_ATLAS.md) often recognized where a patch belonged while missing incorrect combinations. Its reference averaged all healthy products at each position. For a product with several normal variants, that average can include combinations that never occur together.

## Keep whole examples together

We use the same encoder trained on four collections, with the fifth left out. It gives each of 1,024 image patches probabilities over 24 possible visual groups. Adding these probabilities estimates how much of a group is present. A doubled area can come from one larger object or two smaller objects, so this is not yet a physical object count.

For the new product, compare those proportions with each of 96 healthy reference photos. First compare the whole image. Then compare corresponding regions on grids of 2 by 2, 4 by 4 and 8 by 8. At each scale we take the Euclidean distance between square roots of proportions, divided by the number of regions along one side. We average the four distances. The same three nearest photos provide a reference for every part of the image. No product names or supplied component positions enter the model.

## Teach a second network to mark the change

For each of the four source collections, use 48 healthy photos as references. Take the other 48 and replace rectangles of patch codes with displaced codes from another healthy photo. Leave every fifth example unchanged. Repeat the exercise three times. The known rectangles provide training masks, including some patches that may look much like their replacements.

The new network receives three measurements at each scale, from individual patches to the whole image.

- How different are the group proportions from the three intact references?
- Does the patch show a group that is unusually abundant?
- Would the reference normally show a group that is unusually scarce?

Two more measurements compare local appearance with the entire reference collection. A small convolutional network learns to outline the synthetic replacements over 300 updates. Neither neural network receives weight updates from the fifth collection. Its healthy training images provide references and its healthy validation images set the maximum tolerated warning.

## Comparisons

The local control keeps the same nearest photos, training examples and network size. We zero the twelve regional and whole-image measurement channels during training and inference. This tests what those channels contribute to the outline. Both models still use regional information to select the three references.

The neighbors rule raises an alarm when the mean distance to the three intact references exceeds the largest healthy validation distance. The mass rule instead sums the amounts by which predicted patch probabilities exceed 0.1 and compares that sum with its validation maximum. Both mark probabilities above 0.1 on flagged images. We selected this cutoff during retrospective experiments. It is shared across all products.

## Five-product transfer results

Pairs show seeds 42 and 7. Summary Dice percentages average the five product scores equally. Counts add up across all test images. A hit means at least one defective pixel was highlighted.

| Method | Logical Dice | Structural Dice | Combined Dice | Logical hits / 561 | Damage hits / 432 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Local, mass | 23.93 / 16.69 | 5.17 / 3.52 | 21.39 / 15.80 | 136 / 95 | 27 / 22 | 14 / 11 |
| Regional, mass | 27.88 / 21.60 | 5.20 / 7.24 | 25.21 / 20.33 | 149 / 125 | 30 / 28 | 14 / 8 |
| Local, neighbors | 24.71 / 17.36 | 7.06 / 8.72 | 22.09 / 16.59 | 156 / 145 | 65 / 51 | 17 / 15 |
| Regional, neighbors | 27.95 / 21.84 | 9.18 / 9.64 | 25.49 / 20.43 | 156 / 165 | 50 / 61 | 17 / 15 |

The earlier spatial model averaged 15.72 / 8.85% combined Dice. The regional network with the neighbors rule improved combined Dice over the local control in nine of ten product and seed comparisons. The exception was pushpins at seed 42. The first run also lost 15 structural hits overall while improving structural Dice. This is possible when a few large defects are outlined more accurately.

| Omitted product, regional network and neighbors | Logical image AUROC | Structural image AUROC | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 84.31 / 84.75 | 69.39 / 66.52 | 48.30 / 52.25 | 19.75 / 25.88 | 45.31 / 49.16 |
| Breakfast box | 88.63 / 88.83 | 58.78 / 64.00 | 54.10 / 13.65 | 4.34 / 3.87 | 45.12 / 11.39 |
| Screw bag | 70.73 / 74.70 | 79.20 / 80.98 | 1.14 / 1.09 | 8.90 / 8.61 | 2.05 / 1.77 |
| Pushpins | 66.24 / 72.93 | 98.85 / 96.51 | 3.96 / 4.80 | 2.60 / 1.93 | 3.79 / 4.23 |
| Splicing connectors | 69.03 / 71.65 | 51.58 / 59.80 | 32.28 / 37.42 | 10.32 / 7.90 | 31.19 / 35.63 |

The two runs rank abnormal breakfast boxes similarly while their outlines differ sharply. On bags a whole-image estimate of how much material is present is still a poor substitute for identifying individual moving parts. All products remain below the localization targets in this independent architecture. Benchmark failures guided the work, so even holding out target weights does not establish blind generalization.

## Where does the detector fail?

We separated damaged photos by the fraction of annotated pixels after scoring. Here small means at most 5% of the image. An alarm is a distance above the validation limit, before the network tries to draw the defect. Each AUROC compares that subset with all healthy test photos of the same product.

| Product | Small cases | Small alarms | Small AUROC | Larger cases | Larger alarms | Larger AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 77 | 7 / 6 | 65.53 / 61.62 | 17 | 8 / 10 | 86.86 / 88.74 |
| Breakfast box | 73 | 7 / 8 | 50.94 / 57.17 | 17 | 8 / 10 | 92.45 / 93.31 |
| Screw bag | 82 | 13 / 10 | 79.20 / 80.98 | 0 | — | — |
| Pushpins | 81 | 73 / 49 | 98.85 / 96.51 | 0 | — | — |
| Splicing connectors | 77 | 6 / 9 | 51.05 / 56.81 | 8 | 2 / 4 | 56.62 / 88.66 |

On pushpins only 11 / 18 alarms resulted in any overlap. Testing whether the regions responsible for distance also explain the defect would directly address this gap. On breakfast boxes the image score itself barely distinguishes small damage from healthy photos. The two failures warrant different tests.

## Reproduction

Use the same directory order as the earlier transfer test. Replace verify with write to generate the reports. Each row gives the seed, omitted product, method, logical image AUROC, logical pooled Dice, logical photos with any overlap, the corresponding three structural measurements, combined pooled Dice and healthy alarms. AUROC measures the chance a defective image scores above a healthy one, with ties split evenly. Dice includes healthy false positives. Metrics are percentages and verification uses the displayed precision.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_tally_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m normal_parts.shared_tally_sizes /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
python -B -m unittest tests.test_shared_tally
```
