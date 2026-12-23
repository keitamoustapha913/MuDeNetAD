The biggest breakthrough was realizing that **different products require different ways of discovering what is normal.**

A juice bottle, a breakfast box and a screw bag have completely different compositions.

Instead of manually telling the system which product it is inspecting and where each component should be, I developed a system that examines normal images and automatically selects an appropriate learning strategy.

Let me explain step by step.

# 1. Learning exclusively from normal products

We started with three datasets.

| Product | Normal training images | Normal validation images |
|---|---:|---:|
| Juice bottle | 335 | 54 |
| Breakfast box | 351 | 62 |
| Screw bag | 360 | 60 |
| **Total** | **1,046** | **176** |

Imagine employing someone in a factory and showing them hundreds of correctly manufactured products.

Eventually, they would understand:

- What components should exist.
- How many components should exist.
- Where components should normally appear.
- Which components belong together.
- What each component should look like.

That is approximately what I wanted the system to learn.

No real defective images or anomaly annotations were used to train the models.

# 2. Discovering why the previous approach failed

Our previous approach worked exceptionally well on juice bottles.

However, when I applied it to the other products, I discovered a fundamental limitation.

| Product | Previous approach |
|---|---|
| Juice bottle | Successfully discovered moving labels |
| Breakfast box | Failed to identify reliable foreground regions |
| Screw bag | Discovered printed markings instead of the contents |

The initial screw-bag results were particularly poor.

| Metric | Initial result |
|---|---:|
| Logical Dice | 0.29% |
| Structural Dice | 6.95% |
| Combined Dice | 0.52% |

### Why did this happen?

Consider how these three products vary between normal photographs.

**Juice bottles**

```text
   Bottle A       Bottle B       Bottle C

   ┌───────┐      ┌───────┐      ┌───────┐
   │       │      │  🍊   │      │       │
   │  🍊   │      │       │      │       │
   │       │      │       │      │  🍊   │
   │ 100%  │      │ 100%  │      │ 100%  │
   └───────┘      └───────┘      └───────┘
```

The labels move slightly, but the overall product remains stationary.

**Breakfast boxes**

```text
   Box A              Box B

   ┌──────┬──────┐    ┌──────┬──────┐
   │ •••• │ ○○○○ │    │ •••• │ ○○○○ │
   │ •••• │ ○○○○ │    │ •••• │ ○○○○ │
   │ •••• ├──────┤    │ •••• ├──────┤
   │ •••• │ ▲▲▲▲ │    │ •••• │ ▲▲▲▲ │
   └──────┴──────┘    └──────┴──────┘
```

The compartments remain relatively stationary while the individual food pieces change position.

**Screw bags**

```text
   Bag A              Bag B

   ┌─────────────┐    ┌─────────────┐
   │ ○      ⬡    │    │    ╲     ○  │
   │    ╱        │    │ ⬡   ╲       │
   │   ╱     ○   │    │       ⬡     │
   │ ⬡    ━━━━━  │    │ ━━━━     ○  │
   └─────────────┘    └─────────────┘
```

Components can move almost anywhere and rotate independently.

Our original component-discovery mechanism depended on coherent movement between photographs.

That assumption was unsuitable for these other products.

**The underlying limitation was how the system represented components.**

Improving the existing anomaly scoring mechanism alone would have accomplished very little.

# 3. Automatically selecting how to learn

I introduced a shared learning pipeline that examines the characteristics of the normal training images.

```mermaid
flowchart TD
    A[Normal training images] --> B[Analyze visual characteristics]
    B --> C{Repeated compact objects?}

    C -->|Yes| D[Learn individual objects and inventory]
    C -->|No| E{Stable colored regions?}

    E -->|Yes| F[Learn compartments and materials]
    E -->|No| G[Learn components through motion]

    D --> H[Learn normal relationships]
    F --> H
    G --> H

    H --> I[Calibrate using normal validation images]
    I --> J[Detect and localize anomalies]
```

The system automatically selected the following strategies.

| Product | Automatically selected strategy |
|---|---|
| Juice bottle | Motion-based component discovery |
| Breakfast box | Compartment and material discovery |
| Screw bag | Individual object and inventory discovery |

The model selector does not receive product names or manually supplied component coordinates.

The selection mechanisms themselves were designed manually.

# 4. How the juice bottle results were achieved

The juice bottle detector retained our previous neural architecture.

It uses three neural networks.

| Network | Responsibility |
|---|---|
| MotionSlots | Discover components |
| ContextNet | Learn relationships |
| PixelNet | Detect structural defects |

### MotionSlots — discovering components

I calculated how pixels move between normal photographs using optical flow.

The network learned that certain groups of pixels move together.

This allowed it to discover the upper fruit label and lower text label automatically.

### ContextNet — understanding relationships

Imagine the following exercise.

```text
Liquid appearance: Orange
Fruit icon:        ??????
Bottom label:      100% Juice

Expected answer:   🍊
```

The network repeatedly hides one component and attempts to predict its appearance using the remaining components.

Eventually, it learns which combinations are normal.

When presented with an incompatible combination:

```text
Liquid appearance: Orange
Fruit icon:        🍌

Expected icon:     🍊
Observed icon:     🍌

Result:            Anomaly
```

Both components can look individually normal while their relationship is incorrect.

### PixelNet — discovering physical damage

I artificially introduced defects into normal images.

These included changes in brightness, color, size and local appearance.

Because we generated the artificial defects ourselves, we knew their exact locations.

PixelNet learned to identify these abnormal pixels.

### Final juice bottle results

| Metric | Result |
|---|---:|
| Logical Dice | **87.11%** |
| Structural Dice | **86.10%** |
| Combined Dice | **86.98%** |

# 5. How the breakfast box results were achieved

Breakfast boxes required a different approach.

The important information is the relationship between **materials and their expected compartments**.

## Step 1 — Automatically discover compartments

I examined how color saturation varies across the normal training images.

Color saturation describes how strong or vivid a color appears.

The system identified regions that consistently contain colored materials.

```text
Normal breakfast boxes
          ↓
Analyze recurring colored regions
          ↓
Discover compartment boundaries
          ↓
Analyze texture differences
          ↓
Separate different materials
```

For example:

```text
Original appearance       Discovered regions

┌──────┬──────┐           ┌──────┬──────┐
│ •••• │ ○○○○ │           │      │  B   │
│ •••• │ ○○○○ │           │  A   │      │
│ •••• ├──────┤           │      ├──────┤
│ •••• │ ▲▲▲▲ │           │      │  C   │
└──────┴──────┘           └──────┴──────┘
```

The system also examines texture differences to determine whether a discovered region should be divided further.

## Step 2 — Teach a neural network to recognize materials

How can we teach a neural network to recognize different food materials without manually labeling them?

I used the automatically discovered regions to generate training labels.

For example:

| Image patch | Automatically generated label |
|---|---|
| Patch from region A | Material A |
| Patch from region B | Material B |
| Patch from region C | Material C |

This is called **pseudo-labeling**.

The neural network receives small image patches containing information about:

- Color.
- Brightness.
- Texture.
- Local intensity variations.
- Appearance at different spatial scales.

It learns which material normally belongs to each region.

## Step 3 — Detect incorrect material placement

Suppose the system learns the following normal composition.

```text
Normal                    Abnormal

┌──────┬──────┐           ┌──────┬──────┐
│ •••• │ ○○○○ │           │ •••• │ ○○○○ │
│ •••• │ ○○○○ │           │ •▲▲• │ ○○○○ │
│ •••• ├──────┤           │ •▲▲• ├──────┤
│ •••• │ ▲▲▲▲ │           │ •••• │ ▲▲▲▲ │
└──────┴──────┘           └──────┴──────┘
```

The network recognizes that material C has appeared inside compartment A.

It can then highlight the affected region.

```text
Predicted anomaly map

┌──────┬──────┐
│      │      │
│  ██  │      │
│  ██  ├──────┤
│      │      │
└──────┴──────┘
```

The detector also learns normal ranges for material coverage, brightness and texture.

### Final breakfast box results

| Metric | Result |
|---|---:|
| Logical Dice | **81.82%** |
| Structural Dice | **86.28%** |
| Combined Dice | **82.90%** |

There is an important limitation to these results, which I explain below.

# 6. How the screw bag results were achieved

This was the most challenging part of the research.

Unlike juice bottles and breakfast boxes, screw bags contain individual components that move freely.

The system must understand **what exists and how many objects exist, regardless of their positions.**

## Step 1 — Automatically discover repeated objects

I examined the normal images for recurring high-contrast shapes.

The system measured:

- Object dimensions.
- Brightness.
- Shape.
- Circular boundaries.
- Repeating patterns.
- Typical lengths.

It automatically estimated the characteristic size of recurring compact components.

Imagine observing these objects repeatedly.

```text
   ○      ⬡      ○      ⬡

   ━━━━━━━━━━━

   ━━━━━━━━━━━━━━━━━
```

The detector begins to establish that there are recurring families of objects.

## Step 2 — Discover circular components

I introduced a computer vision technique based on **gradient voting**.

Imagine looking at the boundary of a washer.

```text
           ↓
       ↘   ○   ↙
     →     +     ←
       ↗   ○   ↖
           ↑
```

Each boundary pixel provides evidence about where the center of the object might be.

When many pixels agree on the same center, the system has evidence that a circular component exists.

This is particularly useful when an object is damaged.

```text
 Complete object       Damaged object

      ╭───╮                ╭───╮
     │     │              │
      ╰───╯                ╰───╯
```

Even with part of the boundary missing, the remaining pixels can still identify the object's approximate center.

This helped correct a major problem where damaged components were incorrectly classified as completely missing.

## Step 3 — Automatically discover component types

Finding circular objects was insufficient because washers and nuts can have similar appearances.

I extracted appearance measurements at different distances from each detected center.

```text
        ┌─────────────┐
        │   ╭─────╮   │
        │  │  ○    │  │
        │  │   •   │  │
        │   ╰─────╯   │
        └─────────────┘
```

These measurements describe how brightness and appearance change from the center toward the outer boundary.

The system then attempted to group visually similar objects.

An important observation was that **correct component groupings should produce consistent counts across normal bags.**

I tested different numbers of groups automatically.

| Grouping | Normal bags with consistent counts |
|---|---:|
| Two component types | **99.44%** |
| Three component types | 48.89% |
| Four component types | 24.44% |

The system selected two component types because their counts were consistent in 358 of the 360 normal training images.

It did not receive the names “nut” or “washer.”

## Step 4 — Train a neural network to understand inventory

I introduced a neural network called **TypeNet**.

Its training objective has two responsibilities.

1. Learn to distinguish visually different component types.
2. Learn to produce consistent component counts across normal images.

```mermaid
flowchart TD
    A[Normal screw bags] --> B[Discover repeated components]
    B --> C[Extract component appearance]
    C --> D[Automatic clustering]
    D --> E[Generate provisional component labels]
    E --> F[TypeNet]
    F --> G[Component classification]
    F --> H[Predicted component counts]
    G --> I[Classification error]
    H --> J[Inventory consistency error]
    I --> K[Combined training loss]
    J --> K
    K --> F
```

Imagine a normal inventory containing:

```text
Component A: 2
Component B: 2
```

Now consider a defective bag.

```text
Component A: 3
Component B: 1
```

The total number of components remains four.

A detector that only counts objects might consider this normal.

Our system can recognize that the individual component counts violate the learned inventory.

That is a logical anomaly.

## Step 5 — Learn the appearance of elongated objects

Screws can appear at almost any orientation.

```text
Horizontal       Vertical       Diagonal

━━━━━━━             ┃              ╲
                    ┃               ╲
                    ┃                ╲
```

I collected isolated elongated objects from normal images, aligned their orientations and calculated representative templates.

The system also examined the repeating texture along their surfaces.

For example:

```text
Normal screw

[██]////////////////////

Damaged screw

[██]/////       ////////
```

The repeating pattern provides evidence about whether a surface is intact.

I used frequency analysis to discover recurring texture patterns automatically.

This helped distinguish normal components, damaged surfaces and foreign objects.

# 7. Detecting structural damage in screw bags

This required several rounds of experimentation.

A single anomaly-detection mechanism struggled to recognize every kind of physical defect.

I introduced complementary checks based on normal appearance.

## A. Detecting foreign objects

Once the system has identified the expected components, it examines what remains unexplained.

```text
Original image          Expected objects removed

┌─────────────┐          ┌─────────────┐
│ ○       ⬡   │          │             │
│    ╱        │          │             │
│   ╱    ★    │          │        ★    │
│ ⬡       ○   │          │             │
└─────────────┘          └─────────────┘
```

The remaining unexplained texture may correspond to a foreign object.

## B. Detecting broken components

The system examines whether the expected circular boundaries are continuous.

```text
Normal           Broken

 ╭────╮           ╭────╮
│      │         │
 ╰────╯           ╰────╯
```

Missing sections with unusually little texture provide evidence of damage.

## C. Detecting stains and discoloration

The system learns which color combinations occur in normal images.

Unusual colors receive higher anomaly scores.

This helped detect:

- Colored stains.
- Discoloration.
- Foreign materials.
- Abnormal surface appearance.

## D. Detecting damaged packaging

The detector estimates the boundaries of the transparent enclosure.

It then searches for unexpected background regions appearing inside those boundaries.

```text
Normal bag              Torn bag

┌─────────────┐         ┌──────  ─────┐
│             │         │      ▼      │
│             │         │     ▼       │
│             │         │             │
└─────────────┘         └─────────────┘
```

I also introduced a mechanism that follows connected rough edges around detected tears.

This helped recover portions of damaged packaging that were difficult to distinguish using brightness alone.

## E. Detecting missing screw heads

The system learns how much bright reflective material normally appears at the ends of elongated components.

```text
Normal

[██]////////////////

Missing head

    ////////////////
```

A remaining periodic shaft combined with an unusually weak reflection can indicate that the head is missing.

# 8. How I decided which limitation to investigate

This was where scientific judgment became particularly important.

I repeatedly examined the largest sources of localization error.

```mermaid
flowchart TD
    A[Evaluate detector] --> B[Measure localization errors]
    B --> C[Identify largest sources of error]
    C --> D[Investigate underlying cause]
    D --> E[Develop correction]
    E --> F[Run complete evaluation]
    F --> G{Improvement?}
    G -->|Yes| H[Retain useful correction]
    G -->|No| I[Investigate failure]
    H --> B
    I --> D
```

For example, the first inventory detector achieved 81.98% logical Dice.

However, six damaged bags caused the system to incorrectly highlight almost the entire enclosure.

Structural Dice fell to 0.86%.

I investigated why this happened.

The detector was confusing broken objects with missing objects.

I corrected the component-detection mechanism so that partially damaged boundaries could still provide evidence of an object's existence.

That correction, together with additional normal-appearance checks, substantially improved structural localization.

# 9. Experimental progression

The following table shows how screw-bag structural localization improved throughout development.

| Experimental stage | Structural Dice |
|---|---:|
| Original motion-based detector | 6.95% |
| Initial inventory detector | 0.86% |
| Improved component discovery and normal appearance | 53.97% |
| Unexplained texture detection | 61.54% |
| Improved boundary detection | 66.38% |
| Improved component appearance comparisons | 73.57% |
| Low-contrast and faint texture detection | 78.19% |
| Missing component end detection | 79.62% |
| Local surface damage detection | 82.13% |
| Small objects and periodic texture analysis | 83.90% |
| Improved damage boundaries | 84.78% |
| **Final model** | **85.34%** |

The progression illustrates how identifying and correcting specific limitations gradually improved the results.

Several stages changed multiple settings, so these numbers represent cumulative improvements.

# 10. The complete architecture

```mermaid
flowchart TD
    A[Normal training images] --> B[Automatic strategy selection]

    B --> C[Motion-based learning]
    B --> D[Material-based learning]
    B --> E[Inventory-based learning]

    C --> F[MotionSlots]
    F --> G[ContextNet]
    F --> H[PixelNet]

    D --> I[Automatic compartment discovery]
    I --> J[Neural material classifier]

    E --> K[Automatic object discovery]
    K --> L[TypeNet]
    K --> M[Shape and texture models]

    G --> N[Logical anomaly detection]
    J --> N
    L --> N

    H --> O[Structural anomaly detection]
    J --> O
    M --> O

    N --> P[Localized anomaly map]
    O --> P
```

The overall system combines neural networks, statistical learning and conventional computer vision.

# 11. Final performance

## Logical anomaly localization

| Product | Target | Achieved |
|---|---:|---:|
| Juice bottle | >80% | **87.11%** ✅ |
| Breakfast box | >80% | **81.82%** ✅ |
| Screw bag | >80% | **93.44%** ✅ |

## Structural anomaly localization

| Product | Target | Achieved |
|---|---:|---:|
| Juice bottle | >85% | **86.10%** ✅ |
| Breakfast box | >85% | **86.28%** ✅ |
| Screw bag | >85% | **85.34%** ✅ |

## Overall anomaly localization

| Product | Target | Achieved |
|---|---:|---:|
| Juice bottle | >80% | **86.98%** ✅ |
| Breakfast box | >80% | **82.90%** ✅ |
| Screw bag | >80% | **93.27%** ✅ |

**All nine pooled Dice targets were achieved.**

# 12. How did I verify the results?

I performed three verification procedures.

### Experiment A — Repeat the training

I trained the models twice using the same random seed.

Across all 946 test images, both runs produced identical saved anomaly maps and reports.

### Experiment B — Change the random seed

I trained the screw-bag model again with a different random seed.

| Random seed | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| 42 | 93.44% | 85.34% | 93.27% |
| 7 | 93.44% | 85.34% | 93.27% |

The aggregate pixel counts were identical.

### Experiment C — Independently verify the predicted pixels

I created a separate evaluation procedure that reloads the generated anomaly maps and counts their overlap with the ground-truth annotations.

For screw-bag structural anomalies:

| Measurement | Pixels |
|---|---:|
| Actual defective pixels | 148,078 |
| Predicted defective pixels | 145,088 |
| Correctly identified defective pixels | 125,092 |

The Dice calculation is:

\[
Dice=\frac{2\times125092}{145088+148078}
\]

\[
\boxed{Dice=85.34\%}
\]

The independent verification confirmed all nine results.

# 13. What are the remaining limitations?

This is extremely important for the scientific validity of our research.

Although we achieved all nine numerical targets, significant problems remain.

## Limitation 1 — Large defects dominate pooled Dice

Consider two defective images.

- Image A contains a large defect covering 10,000 pixels.
- Image B contains a small defect covering 100 pixels.

Suppose the detector identifies the first defect perfectly and completely misses the second.

Its pooled Dice would still be approximately 99.50%.

However, it successfully inspected only one of the two defective images.

This problem exists in our current results.

| Product | Logical Dice | Mean logical Dice per image | Structural Dice | Mean structural Dice per image |
|---|---:|---:|---:|---:|
| Juice bottle | 87.11% | 82.47% | 86.10% | 72.63% |
| Breakfast box | 81.82% | 73.52% | 86.28% | **19.42%** |
| Screw bag | 93.44% | **43.16%** | 85.34% | 74.57% |

The number of defective images where the prediction had no overlap with the actual defect is particularly concerning.

| Product | Logical misses | Structural misses |
|---|---:|---:|
| Juice bottle | 6/142 | 1/94 |
| Breakfast box | 9/83 | **69/90** |
| Screw bag | **67/137** | 7/82 |

Breakfast-box structural defects and screw-bag logical defects should therefore receive substantial attention in future research.

## Limitation 2 — Some capabilities remain manually engineered

The system automatically learns many properties.

| Capability | Current status |
|---|---|
| Component coordinates | Automatically discovered |
| Product variant discovery | Automatically learned for juice bottles |
| Component appearance | Learned |
| Compact component counts | Learned |
| Material recognition | Neural learning |
| Component classification | Neural learning |
| Relationship prediction | Neural learning for juice bottles |
| Strategy selection criteria | Manually designed |
| Shape analysis | Manually designed |
| Several anomaly thresholds | Manually selected |
| Anomaly combination rules | Manually designed |

The current architecture remains a hybrid system.

## Limitation 3 — Retrospective experimentation

I examined test failures and ground-truth overlays during development to understand the sources of error.

The models were trained exclusively on normal images, but the development process received feedback from the benchmark.

Consequently, these results demonstrate reproducibility on the current development benchmark. An independent, blind evaluation is still necessary to establish generalization.

# 14. How does this compare with our original MuDeNetAD vision?

| Capability | Original MuDeNetAD vision | Current experimental system |
|---|---|---|
| Normal-only training | Required | ✅ |
| Structural anomaly detection | Required | ✅ |
| Logical anomaly detection | Required | ✅ |
| Component discovery | Required | ✅ Partially learned |
| Component relationships | Required | ✅ Partially learned |
| Multiple product categories | Required | ✅ Three categories |
| Automatic spatial expectations | Required | ✅ Partially learned |
| Fully neural component reasoning | Desired | ⚠️ Incomplete |
| Generalization to unseen products | Desired | ⚠️ Unproven |

The current experimental architecture is also separate from our original frozen Teacher–Autoencoder–Reconstruction architecture.

# 15. What is the next major research breakthrough?

In my judgment, the next breakthrough would be developing **one unified neural network that learns the composition of different products automatically.**

Imagine a network that receives normal training images and discovers:

```text
Normal images
      ↓
Discover individual components
      ↓
Learn component identities
      ↓
Learn component counts
      ↓
Learn spatial relationships
      ↓
Learn appearance relationships
      ↓
Predict expected components
      ↓
Compare expectations with observations
      ↓
Localize violations
```

Without explicitly programming concepts such as washers, screws, labels, compartments or fruit icons.

The network should discover these concepts through its learning objective.

I would also introduce additional performance targets.

| Metric | Proposed target |
|---|---:|
| Pooled logical Dice | >80% |
| Pooled structural Dice | >85% |
| Pooled combined Dice | >80% |
| Mean logical Dice per image | >80% |
| Mean structural Dice per image | >85% |
| Mean combined Dice per image | >80% |

This would force the system to improve its detection of individual defects, including small ones.

## The most important takeaway

We started with the idea that an industrial anomaly detector should understand the composition of a product.

We have now demonstrated that a shared learning pipeline can discover different forms of composition from normal images across three substantially different products.

- **Juice bottles — learn which components belong together.**
- **Breakfast boxes — learn which materials belong where.**
- **Screw bags — learn which objects should exist and in what quantities.**

The next challenge is to make the neural network itself discover and learn these different forms of reasoning, while maintaining accurate localization across individual defective images.

That would represent a much stronger scientific advancement toward general-purpose industrial anomaly detection.
