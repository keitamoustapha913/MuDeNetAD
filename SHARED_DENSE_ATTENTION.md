# How much of a product should the inspector hide?

A banana icon can look perfectly normal within its own label. To recognize that it sits on a bottle of orange juice, the inspector needs information from elsewhere on the bottle. We tested whether predicting a missing color from nearby patches teaches the right skill for logical defects.

**The network became good at filling in healthy patches and still missed most logical defects.** Comparing with healthy photographs chosen using the rest of the product improved logical localization. Most of the gain came from bottles. This is a separate research model. The main inspector and its benchmark masks have not changed.

## Predicting a hidden patch

For each product we learned 32 representative colors from the first 96 healthy training images. We used images with a 640-pixel long edge and divided them into nonoverlapping 8 × 8 pixel cells. A neural network sees the eight surrounding cells one step away and the eight cells three steps away in the same directions. It never sees the center. It predicts a probability for each of the 32 colors. It trains for 700 updates on ordinary healthy patches with no simulated damage, product names or supplied part coordinates.

On healthy validation photos, the predicted average color was much closer to the hidden color than an estimate based only on what usually appears at that position. Each pair shows seeds 42 and 7. The [validation report](shared_dense_prior.txt) gives root mean square error in color levels from 0 to 255. Lower is better.

| Product | Position alone | Surrounding cells |
|---|---:|---:|
| Juice bottle | 27.54 / 27.55 | 5.91 / 5.90 |
| Breakfast box | 28.98 / 28.99 | 12.43 / 12.56 |
| Screw bag | 24.96 / 24.96 | 10.64 / 10.36 |
| Pushpins | 26.81 / 26.81 | 11.25 / 11.22 |
| Splicing connectors | 44.47 / 44.47 | 9.91 / 9.67 |

We tried two ways to use the prediction on [432 physically damaged photos](shared_dense_identity.txt). First we ranked healthy examples at the same position by the similarity of their predicted distributions, then compared the observed center with the closest color among the top eight. This found 22 / 25 damaged photos. Taking the first eight found 11 / 11, and searching all 96 found 20 / 20. Scoring the distance from the predicted average found 11 / 10. Scoring against the entire predicted distribution found 47 / 35.

## Looking beyond the immediate surroundings

We hid a rectangular region and asked which healthy training photos looked most similar elsewhere. Each visible region contributes a color histogram. During training the model learns how strongly each visible region should influence the choice of reference photos for each hidden region. A photo cannot select itself, and the hidden region cannot influence its own reference selection.

The model learns by predicting the hidden histogram from a weighted average of reference histograms. It then uses those same photo weights to predict color frequencies at each position in the hidden region. The equal-weight control keeps each hidden region's total learned weight and distributes it evenly among the visible regions. The position-only control gives every reference photo the same weight.

In this experiment a hit means at least one correct pixel on a defective photo. Healthy alarms count good photos with any predicted defect. Mean logical Dice gives each logical photo equal weight and includes complete misses. The 1,568 test photos include 561 logical defects, 432 physical defects and 575 healthy products.

| Evidence for expected colors | Logical hits | Physical hits | Healthy alarms | Mean logical Dice |
|---|---:|---:|---:|---:|
| Product-wide color frequencies | 21 / 19 | 58 / 57 | 9 / 8 | 1.63 / 1.47% |
| Position only | 69 / 75 | 73 / 74 | 19 / 24 | 6.67 / 6.83% |
| Nearby cells only | 7 / 5 | 47 / 35 | 8 / 5 | 0.29 / 0.14% |
| Position and nearby cells | 21 / 14 | 70 / 53 | 15 / 11 | 1.04 / 0.76% |
| Other regions, 4 × 4 equal weights | 85 / 107 | 75 / 82 | 21 / 18 | 9.23 / 11.54% |
| Other regions, 4 × 4 learned weights | 86 / 107 | 70 / 82 | 12 / 17 | 9.40 / 11.46% |

The equal-weight control explains most of the logical improvement. Learning which regions to emphasize lowered healthy alarms in both runs, with five fewer physical hits in the first. The comparison with nearby cells also changes how the reference colors are estimated, so it cannot isolate the effect of hiding a larger area.

## How sensitive is the result to region size?

We repeated the [region comparison](shared_dense_attention.txt) with three grid sizes. Each grid covers the whole photo, including edges. Changing the grid changes both the size of the hidden area and the number of learned relationships.

| Grid with learned weights | Logical hits | Physical hits | Healthy alarms |
|---|---:|---:|---:|
| 2 × 2 | 68 / 94 | 75 / 82 | 22 / 26 |
| 4 × 4 | 86 / 107 | 70 / 82 | 12 / 17 |
| 8 × 8 | 88 / 71 | 78 / 76 | 29 / 24 |

The 4 × 4 model improved logical hits over the position-only control in both runs while reducing alarms. The 8 × 8 model lost that advantage in the second run. Bottles contributed 69 / 90 of the 4 × 4 model's 86 / 107 logical hits. Breakfast boxes, screw bags and pushpins together contributed only 3 / 5. A fixed grid can divide an object or place different objects in the same region across photos. The next comparison should use learned groups of related patches in place of fixed rectangles. These experiments do not establish that the network discovered individual components.

## Reproduction and limits

The [patch](normal_parts/shared_dense_identity.py), [position](normal_parts/shared_dense_prior.py) and [region](normal_parts/shared_dense_attention.py) experiments use the same healthy data and separate fits for each product. The 32-color palette uses a sample of 32,768 training cells. To score a color, each possible center contributes a Gaussian weight based on its distance from the observed color, with a width of 0.08 on channels scaled to [−1, 1]. We take the square root of the negative log of the probability-weighted sum. The combined position and nearby model uses the normalized geometric mean of the two predicted distributions.

The region model uses squared distances between square roots of color frequencies. A softmax over negative weighted distances assigns reference weights. We optimize nonnegative region weights for 160 updates using cross entropy on healthy histograms. For position estimates, a single extra observation distributed according to overall color frequencies smooths the 96 healthy examples.

Each method smooths scores over a 3 × 3 neighborhood and sets its threshold at the highest healthy validation score. A connected area above half this threshold is retained if it contains a score above the threshold. No test annotation enters fitting or calibration. Test feedback has guided research, and evaluation on new products remains necessary.

Run from the repository root in the project environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for study in identity prior attention
do
    python -m normal_parts.shared_dense_"$study" "${roots[@]}" > "$study.txt"
    diff -u "shared_dense_$study.txt" "$study.txt"
done
```
