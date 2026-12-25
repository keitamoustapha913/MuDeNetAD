# How well can MuDeNetAD inspect five products?

Imagine an inspector who learns by looking at good products. A scratch is a physical problem. A perfectly printed banana label on a bottle of orange juice is a logical problem. In both cases the inspector must highlight the part of the photograph that explains the problem.

We tested 1,568 photographs. There were 575 good products, 561 with logical problems and 432 with physical damage. We ran the evaluation with two different starting points for training, called seeds 42 and 7. Both use the same test photographs.

## The full detector

The full detector combines neural networks with checks we designed by hand. Each cell below shows the range over the two runs. Dice measures how closely the highlighted area overlaps the marked defect. A perfect match scores 100% and no overlap scores 0%.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Target | >80% | >85% | >80% |
| Juice bottle | 88.44–89.23% | 86.55–86.63% | 88.21–88.90% |
| Breakfast box | 88.46–88.56% | 87.49–87.67% | 88.30–88.44% |
| Screw bag | 96.83–96.98% | 85.28–85.48% | 96.60–96.75% |
| Pushpins | 93.49–93.51% | 85.44–85.63% | 93.37–93.39% |
| Splicing connectors | 94.35% in both | 87.02–87.17% | 93.96–93.97% |

All 15 targets passed twice. These are pooled scores. We combine pixel counts across photographs before scoring, so a large defect contributes more than a small one. Combined Dice pools logical and physical defects together. A 90% score does not mean 90 out of 100 products were inspected correctly.

In both runs the highlighted area touched the defect on all 561 logical cases. That can mean only partial overlap. Physical damage was harder. The detector completely missed 14 or 16 of 90 damaged breakfast boxes, 9 of 85 damaged connectors and 8 of 82 damaged screw bags. Giving each damaged breakfast box equal weight reduces its structural score to 57.39–58.75%.

The [full evaluation](CLOSED_EDGES.md) can be checked with `python -m normal_parts.closed_edges_results` using the `enclosing` results.

## What we want the system to learn by itself

| Product | Question the detector needs to answer |
|---|---|
| Juice bottle | Does the fruit picture match the liquid, and is the fill level normal? |
| Breakfast box | Is each kind of food in its usual compartment? |
| Screw bag | Are the right numbers of each kind of part present, even when they move around? |
| Pushpins | Does each slot contain the expected number of pins, and are the dividers intact? |
| Splicing connectors | Do the wires and their connections match the patterns seen in good examples? |

The [shared logical experiment](NEURAL_CUT.md) explores how to learn these checks from normal images. It evaluates different ways to use the patterns learned from each product. The selection rules still involve engineering. The experiment reuses saved predictions for unchanged stages. Its scores cover logical localization only.

Training used good photographs. We examined benchmark mistakes during development and used them to choose improvements. These five products therefore show progress on a known benchmark. A fair test of generalization still needs fresh data and a fixed method.
