The biggest breakthrough was teaching the neural network to **discover the components of a product by observing how they vary across normal images**.

Previously, we manually told the system where to look for the fruit icon, liquid and labels. This time, the system learned those regions automatically.

Let me explain step by step.

# 1. Learning from normal images

We started with **335 defect-free juice bottle images**.

Imagine giving a child hundreds of pictures of normal juice bottles without explaining what a bottle, label or fruit icon is.

Eventually, the child might notice that:

- Some regions always look similar.
- Some regions change color.
- Some regions move slightly between photographs.
- Certain colors always appear with certain pictures.

That is approximately what we encouraged the neural network to discover.

# 2. Automatically discovering components

This was the first major challenge.

How can a computer discover a label without knowing what a label is?

### The key observation — things that move together probably belong together

Imagine three normal bottles with slightly different label positions.

```text
 Image 1         Image 2         Image 3

 ┌───────┐       ┌───────┐       ┌───────┐
 │       │       │ ┌───┐ │       │       │
 │ ┌───┐ │       │ │ 🍊│ │       │       │
 │ │ 🍊│ │       │ └───┘ │       │ ┌───┐ │
 │ └───┘ │       │       │       │ │ 🍊│ │
 │       │       │       │       │ └───┘ │
 │ 100%  │       │       │       │ 100%  │
 │       │       │ 100%  │       │       │
 └───────┘       └───────┘       └───────┘
```

The bottle itself stays approximately stationary, while the two labels move independently.

I used a computer vision technique called **Optical Flow** to estimate these movements between normal photographs.

Then I trained a neural network called **MotionSlots** to discover groups of pixels that move together.

### How MotionSlots learns

The network receives movement information with some information randomly removed. Its task is to reconstruct the missing information through a limited number of internal representations called slots.

```mermaid
flowchart TD
    A[Normal images] --> B[Estimate pixel movements]
    B --> C[Randomly hide movement information]
    C --> D[Neural encoder]
    D --> E[8 motion slots]
    E --> F[Reconstruct movements]
    F --> G[Measure reconstruction error]
    G --> D
```

The network automatically discovered two stable moving regions corresponding to:

- The upper fruit label.
- The lower text label.

Here is the actual discovery result.

![Automatically discovered components](./.artifacts/learned_full/regions.png)

**I never supplied the coordinates of these two components to the network.**

The system discovered them through their movement patterns.

# 3. Automatically discovering product variants

The next challenge was discovering that different kinds of juice exist.

I used color distributions and unsupervised clustering to group similar normal images.

The system evaluated different possible numbers of groups and automatically selected **three**.

| Discovered group | Normal images | Human interpretation |
|---|---:|---|
| Group A | 112 | Orange juice |
| Group B | 111 | Cherry juice |
| Group C | 112 | Banana juice |

The algorithm did not receive fruit names or a predefined number of juice variants.

It discovered the groups from visual similarities.

# 4. Teaching the network relationships

This is arguably the most important part of the research.

We now have automatically discovered components and product variants.

But how do we teach the network that orange juice should have an orange icon?

I introduced a second neural network called **ContextNet**.

Its learning mechanism is similar to a fill-in-the-blank exercise.

### Training example 1

```text
Liquid appearance: Orange
Fruit icon:        ??????
Bottom label:      100% Juice

Network prediction: 🍊
```

### Training example 2

```text
Liquid appearance: ??????
Fruit icon:        🍒
Bottom label:      100% Juice

Network prediction: Cherry-colored liquid
```

During training, the network repeatedly hides one component and attempts to predict it using the remaining components.

Because every training image is normal, the network learns which combinations are expected.

## What happens during inference?

Suppose we introduce this abnormal bottle.

```text
Liquid appearance: Orange
Fruit icon:        🍌
Bottom label:      100% Juice
```

The network performs two predictions.

| Hidden component | Expected | Observed | Result |
|---|---|---|---|
| Fruit icon | 🍊 | 🍌 | Anomaly |
| Liquid | Banana-colored | Orange-colored | Anomaly |

The system can now identify a relationship violation even though both individual components are visually normal.

### An interesting discovery

I measured how accurately the network could predict each component's features from the others during training.

| Component | Explained variation |
|---|---:|
| Global appearance | 99.00% |
| Upper fruit label | 98.85% |
| Lower text label | 1.64% |

This makes sense.

Knowing the fruit icon tells us a lot about the expected liquid. Knowing that the bottom label says "100% Juice" tells us very little about which juice is inside.

**The network automatically discovered which relationships were informative.**

# 5. Learning where components should be

Knowing what components belong together is only half the problem.

We also need to detect whether they are in the correct positions.

For every discovered component, the system learns:

- Its typical position.
- Its typical dimensions.
- How much movement is normal.
- Its normal appearance.
- How much appearance variation is acceptable.

For example, the system might learn that a certain component normally moves approximately 15 pixels vertically.

```text
Normal variation            Abnormal displacement

┌─────────────┐             ┌─────────────┐
│             │             │             │
│ ┌─────────┐ │             │             │
│ │   🍊    │ │             │             │
│ └─────────┘ │             │             │
│             │             │ ┌─────────┐ │
│             │             │ │   🍊    │ │
│             │             │ └─────────┘ │
└─────────────┘             └─────────────┘
```

The expected location is learned from the training images.

This allows the system to detect missing, displaced and exchanged components without manually specifying their expected coordinates.

# 6. Teaching the network structural anomaly detection

Logical anomaly detection alone was insufficient.

We still needed to detect scratches, foreign materials, damaged labels and color abnormalities.

I introduced a third neural network called **PixelNet**.

### The problem

We only have normal training images.

How can we teach a neural network to detect defects without providing real defective training images?

### The solution — synthetic defects

We artificially modify small areas of normal images.

```text
Normal image       Artificial defect     Generated training mask

⬜⬜⬜⬜⬜          ⬜⬜⬜⬜⬜             ⬛⬛⬛⬛⬛
⬜⬜⬜⬜⬜          ⬜🟥🟥⬜⬜             ⬛⬜⬜⬛⬛
⬜⬜⬜⬜⬜          ⬜🟥🟥⬜⬜             ⬛⬜⬜⬛⬛
⬜⬜⬜⬜⬜          ⬜⬜⬜⬜⬜             ⬛⬛⬛⬛⬛
```

Since we created the artificial defect ourselves, we automatically know its exact location.

I generated variations involving:

- Color changes.
- Brightness changes.
- Different affected areas.
- Different defect sizes.
- Sharp and blurred defect boundaries.

PixelNet learns to recognize these abnormal deviations from the expected normal appearance.

No real anomaly annotations were needed for training.

This is a form of **self-supervised anomaly detection**.

# 7. Correcting false positives

One of the biggest difficulties was that normal bottles contain reflections, changing illumination and natural variations.

The network initially considered some of these variations anomalous.

For example:

- A reflection on the glass.
- A slightly displaced label.
- A small difference in liquid height.
- A normal brightness variation.

I used 54 additional normal validation images to estimate which regions naturally produce uncertain predictions.

The system learns to be more tolerant in those regions.

I also introduced component-specific comparisons so that a moving label is compared with its expected appearance in its own local coordinate system.

This substantially reduced false detections.

# 8. The complete architecture

The resulting experimental architecture looks like this.

```mermaid
flowchart TD
    A[Normal training images] --> B[Automatic image alignment]
    B --> C[Appearance clustering]
    B --> D[Optical flow]

    D --> E[MotionSlots neural network]
    E --> F[Automatic component discovery]

    C --> G[Normal appearance models]
    F --> G

    G --> H[ContextNet]
    G --> I[PixelNet]
    G --> J[Spatial expectations]

    H --> K[Logical anomaly map]
    I --> L[Structural anomaly map]
    J --> M[Position anomaly map]

    K --> N[Anomaly map fusion]
    L --> N
    M --> N

    N --> O[Final localized anomaly map]
```

The three neural networks have different responsibilities.

| Neural network | Responsibility | Question it answers |
|---|---|---|
| MotionSlots | Component discovery | What belongs together? |
| ContextNet | Relationship learning | What should appear together? |
| PixelNet | Structural localization | Which pixels look abnormal? |

# 9. How I achieved the results through experimentation

I investigated the largest sources of error at each stage.

| Experimental stage | Logical Dice | Structural Dice |
|---|---:|---:|
| Initial automatic component model | 76.32% | 59.48% |
| Improved component identity handling | 85.01% | 66.92% |
| Neural pixel classifier | 84.56% | 68.75% |
| Improved calibration | 84.38% | 75.43% |
| Component-specific appearance correction | — | 83.97% |
| **Final model** | **87.11%** | **86.10%** |

Some experiments improved one metric while reducing another. I used these results to decide which underlying limitation to investigate next.

## Final performance

| Metric | Logical | Structural | Combined |
|---|---:|---:|---:|
| Image AUROC | 99.95% | 99.26% | 99.68% |
| Pixel AUROC | 96.15% | 98.39% | 96.42% |
| AUPRO | 91.04% | 91.66% | 91.06% |
| Precision | 90.89% | 87.38% | 90.42% |
| Recall | 83.64% | 84.86% | 83.80% |
| **Dice** | **87.11%** | **86.10%** | **86.98%** |

# 10. How do we know the network actually learned something?

I conducted three important experiments.

### Experiment A — Disable relationship reasoning

I disabled the joint relationship alarms while keeping the remaining system intact.

| Configuration | Logical Dice |
|---|---:|
| Relationship alarms disabled | 71.54% |
| Relationship alarms enabled | 87.11% |

An improvement of **15.58 percentage points**.

This demonstrates the contribution of relationship reasoning.

### Experiment B — Exchange components

I artificially exchanged discovered fruit regions between normal validation images.

| Experiment | Detected conflicts |
|---|---:|
| Same juice type | 0/54 |
| Different juice type | 54/54 |

The system distinguished compatible and incompatible combinations on all these synthetic examples.

### Experiment C — Rotate the entire training dataset

This was particularly important because we wanted to eliminate manually programmed geometry.

I rotated all the normal training images by 90 degrees and trained the system again.

It rediscovered both components.

| Component | Spatial overlap after reversing rotation |
|---|---:|
| Lower label | 83.00% IoU |
| Upper label | 90.91% IoU |

This provides evidence that component discovery follows the visual data.

# 11. How does this compare with our previous approach?

| Capability | Previous detector | New neural approach |
|---|---|---|
| Component coordinates | Manually defined | Automatically discovered |
| Number of product variants | Predefined | Automatically selected |
| Component relationships | Manually implemented rules | Neural prediction |
| Expected component positions | Partially predefined | Learned |
| Structural anomaly scoring | Statistical rules | Neural and statistical |
| Logical Dice | **89.99%** | 87.11% |
| Structural Dice | **86.66%** | 86.10% |
| Combined Dice | **89.57%** | 86.98% |

We sacrificed a small amount of performance while eliminating the requirement to manually specify product geometry.

That is an important research advancement.

# 12. What are the remaining limitations?

I want to distinguish what we have demonstrated from what remains scientifically unproven.

The current system:

- Still uses conventional computer vision alongside neural networks.
- Contains manually selected thresholds and processing rules.
- Depends on sufficient movement between normal examples.
- Assumes reasonably consistent camera positioning.
- Has only been evaluated on the juice bottle category.
- Was developed using feedback from test failures, so the benchmark is retrospective.

It is also a separate experimental architecture from the original MuDeNet T–A–R2 architecture.

## The most important takeaway

We started with the idea that an anomaly detector should understand the composition of a product.

We have now demonstrated that a system can learn, from normal images:

1. **What components exist.**
2. **Where those components normally appear.**
3. **Which components belong together.**
4. **How individual components normally look.**
5. **Where certain violations occur.**

The next major scientific milestone would be demonstrating that the same unchanged algorithm can learn completely different products, such as breakfast boxes, screw bags, pushpins and splicing connectors, without product-specific modifications.

That would provide much stronger evidence of general-purpose industrial anomaly detection.
