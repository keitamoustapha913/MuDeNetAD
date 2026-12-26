# Which pixels belong to a component?

A network can count the pins in every good tray correctly and still highlight far too much of a damaged tray. In one run, the network treated a median of 44,060 pixels on a good validation photo as pin material. In the first two runs it selected only 20,509 and 20,699. All six runs had zero count errors on good validation trays. Counting could not expose the problem.

We checked the original counting stage against the [full inspector with size limits](THIN_PARTS.md#six-complete-reruns-with-the-component-size-limit). On the weakest run, seed 23, the two stages had the same area and overlap counts on 90 of 91 logical defects. On one tray with 29,944 marked pixels, the count model highlighted 71,475 pixels, of which 27,928 were correct. Most of the excess area was already present before the final shape checks.

## Selecting a color model from good images

For each start we kept the discovered landmarks fixed and trained three small networks using consecutive seeds. Each network learns to distinguish colors sampled near the discovered centers from colors sampled across the image. We also tried the median of the three outputs for each color.

A good color model should recognize pixels near the centers without claiming too much of the rest of the photo. We tested two ways to rank the four candidates on the same good validation images.

* **Probability loss** penalizes low probabilities near centers and high probabilities across the whole image using logarithmic loss.
* **Decision loss** adds the fraction of samples near centers missed by the model to the fraction of the whole photo it selects. It uses the same 0.5 cutoff as the original component counter.

The whole photo includes some foreground. Neither score uses human labels, product coordinates or test photographs. Both criteria are designed by hand. If the proposed model cannot separate normal and doubled counts, the fit falls back to the original network.

## Counting stage alone

| Start | Original logical Dice | Probability loss | Decision loss | Selected validation pixels, median |
|---|---:|---:|---:|---:|
| 42 | 88.21% | 81.35% | 88.21% | 20,509 |
| 7 | 87.80% | 87.80% | 87.80% | 20,699 |
| 13 | 88.08% | 88.08% | 88.08% | 20,707 |
| 17 | 86.73% | 86.72% | 87.06% | 23,024 |
| 23 | 75.37% | 88.27% | 88.27% | 20,429 |
| 31 | 87.24% | 87.41% | 87.54% | 20,799 |

The decision loss kept the original model at starts 42, 7 and 13. It chose the second network for 23 and the third for 17 and 31. Every chosen model touched all 91 logical defects. Probability loss picked a model covering 43,779 validation pixels at start 42, reducing logical Dice by almost seven points. The decision loss was tested after observing that regression. These are retrospective comparisons on the same benchmark. The networks in neighboring runs can share training seeds.

## Reproduction

Set ROOT to the pushpin dataset. Use separate existing output directories and repeat the commands at seeds 42, 7, 13, 17, 23 and 31.

```sh
python -m normal_parts.role_diagnostic SEED ROOT ORIGINAL
python -m normal_parts.role_palette SEED ROOT SOFT
python -m normal_parts.role_palette SEED ROOT HARD --hard
python -m normal_parts.repeated_inspector_check SEED ROOT FULL --palette-hard
```

The first three studies are grouped by seed in `normal_parts_role_diagnostic.json.xz`, `normal_parts_role_palette.json.xz` and `normal_parts_role_hard.json.xz`. Run `python -m normal_parts.role_palette_results` for the counting-stage comparison. The full experiment selects a palette only when the shared composition model reaches the repeated-component path. The other paths retain their existing learning procedures.
