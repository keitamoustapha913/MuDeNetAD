# What can a color detector learn from five products?

The [compartment model](SHARED_DENSE_COMPARTMENT.md) can recognize a broken part but often misses a stain that leaves its shape intact. A few healthy reflections also have colors that appear nowhere in the training set. We tested whether nearby pixels can help distinguish a patch of new material from an isolated color change.

## Training and calibration

Each product supplies 96 healthy training photos. The [network](normal_parts/shared_dense_repaint.py) sees distances to colors occurring at least once, ten times and a hundred times in a healthy palette with 64 levels per channel. We take the logarithm of one plus each distance and add averages over 3 × 3 and 9 × 9 neighborhoods. The same nine measurements go to one small neural network across products. Product names and coordinates are absent.

We build a training palette from the first 48 images and sample six patches from each remaining image. We reuse the [paint simulator](normal_parts/shared_pigment.py) to blend colored ellipses into some patches, leaving others unchanged. The network predicts which pixels were covered. Training uses 600 batches of 1,024 pixels. The two runs share sampled examples and vary network initialization and batch order.

At inspection we use all 96 healthy training photos for the palette. Each product's healthy validation photos establish the highest local and broad averages of distance to the nearest observed color. A strict warning requires both a local score above its maximum and a broad score above twice its maximum at the same pixel. Only connected groups of positive network predictions touching a warning remain. The direct method instead groups local scores above 70% of their limit.

## Standalone results

The [replay](shared_dense_repaint.txt) includes all 1,568 photos. A hit requires one or more correctly marked pixels. Each pair shows seeds 42 and 7. The table uses the strict warning. The excluded network is retrained using the other four products. Its palette and alarm calibration still come from the target product.

| Product | Physical hits, shared | Direct structural Dice | Shared structural Dice | Excluded structural Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 10 / 10 of 94 | 3.167% | 19.497 / 18.929% | 20.546 / 19.541% |
| Breakfast box | 4 / 4 of 90 | 0.540% | 1.149 / 1.109% | 1.175 / 1.089% |
| Screw bag | 12 / 12 of 82 | 5.716% | 11.376 / 10.906% | 11.478 / 10.913% |
| Pushpins | 28 / 28 of 81 | 37.610% | 36.726 / 36.087% | 36.684 / 35.444% |
| Splicing connectors | 11 / 11 of 85 | 5.863% | 6.082 / 5.954% | 6.003 / 5.883% |

The shared network at the ordinary broad limit located 87 of 432 damaged products and flagged nine of 575 healthy products in each run. Doubling the broad limit removed all nine alarms and reduced physical hits to 65. The direct color method scored higher on pushpins alone. The transfer results suggest the learned outline rule works with a new product's own palette. These are still retrospective comparisons on familiar benchmarks.

## Adding color to the experimental pushpin inspector

Only the pushpin experiment has the earlier compartment archives. We unpack those masks at full evaluation resolution. In the first trial a color warning of just 35 pixels displaced an 18,976-pixel inventory warning on logical tray 019. We now retain the old outline when the new area is less than a quarter of the old one. Otherwise, we expand the color outline by one pixel in the four cardinal directions. If at least half the new outline overlaps the old one, it replaces the old prediction. Otherwise we keep both.

| Method | Physical hits of 81 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 21 / 22 | 14.511 / 15.740% | 33.910 / 33.758% |
| Union, no expansion | 45 / 46 | 37.454 / 38.686% | 53.145 / 53.023% |
| Replacement without size guard or expansion | 45 / 46 | 36.599 / 37.813% | 52.242 / 52.108% |
| Size guard without expansion | 45 / 45 | 38.004 / 38.970% | 54.376 / 53.937% |
| Size guard and expansion, direct | 45 / 46 | 35.785 / 36.720% | 55.337 / 54.419% |
| Size guard and expansion, excluded | 45 / 45 | 38.696 / 39.896% | 57.732 / 57.213% |
| Size guard and expansion, shared | 45 / 45 | 38.737 / 39.714% | 57.784 / 56.900% |

The saved shared predictions improved 26 / 25 damaged photos and lowered Dice on none compared with the compartment model. In run 7 the guard rejected a real stain on 029 because an earlier incorrect warning was much larger. Both runs marked the wrong area on 068. Thirty-six damaged photos still had no overlap in each run.

Reloading the archives gave 16,079 / 16,086 correct pixels among 22,785 / 23,674 predicted and 32,867 actual defective pixels. Logical predictions stayed unchanged with 91 of 91 hits and 92.322 / 91.800% pooled Dice. Neither run flagged a healthy tray. Combined Dice reached 91.837 / 91.300%. The main five-product inspector stays unchanged.

## Reproduce

Run from the repository root with the research environment active. The size guard and expansion were chosen after inspecting benchmark errors. A blind evaluation remains necessary.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.shared_dense_repaint_report "$out" "${roots[@]}" > "$out/report.txt"
diff shared_dense_repaint.txt "$out/report.txt"
for seed in 42 7
do
  cmp "shared_dense_repaint_pushpins_${seed}.txt.xz" "$out/shared_dense_repaint_pushpins_${seed}.txt.xz"
done
python -m unittest tests.test_shared_dense_repaint
```
