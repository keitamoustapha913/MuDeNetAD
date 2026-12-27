# Can texture and color disagree about product identity?

[Overlapping regional votes](SITE_RELIABLE.md) missed all 22 large bottle mismatches. We tested two ways to predict a normal appearance group. A color predictor compares the pixels with high variation between groups to group averages. A convolutional network predicts the group from grayscale detail, computed by subtracting a local average.

We changed the clustering input to square-root color histograms of 144 by 144 images. The existing normal-only cluster selector found three groups on bottles (112, 111 and 112) and connectors (120 each). Boxes, bags and pins returned one group, so this experiment left their masks unchanged. This design cannot address their remaining logical errors.

## Does hiding the dominant color region help?

We removed pixels whose between-group variation exceeds 30% of its peak. We also removed a two-pixel margin so their signal cannot leak through the five by five averaging filter. Both versions use the same neural architecture and training steps. We require both classifiers to agree on every normal validation photo before enabling a binary disagreement warning.

| Good validation disagreements | Visible detail, starts 42 / 7 | Masked detail, starts 42 / 7 |
|---|---:|---:|
| Bottles | 0 / 0 | 3 / 2 |
| Connectors | 7 / 9 | 25 / 31 |

Masking disabled the binary check everywhere. The visible network can still see the dominant region's texture. This experiment cannot prove that the network recognized an icon independently of the liquid.

## Limiting broad warnings

Adding a warning to blank masks whenever the visible classifier disagreed recovered 12 / 15 logical misses. But bottle structural Dice dropped from 49.80% / 54.03% to 40.46% / 45.58%. A broad warning can overwhelm a small area of physical damage.

We therefore required both neural starts to disagree with the color predictor. Each network's probability for its preferred alternative must be at least its lowest probability for the matching group on good validation photos. The two networks can prefer different alternatives. We preserve all existing nonempty predictions. The added mask covers pixels above 20% of the maximum variation between group means. The confidence rule and outline threshold were selected retrospectively.

| Measure | Previous experimental detector | With confirmed disagreement |
|---|---:|---:|
| Bottle logical Dice | 59.11 / 59.51 | 63.32 / 63.61 |
| Bottle mean logical Dice | 50.63 / 49.94 | 54.95 / 54.26 |
| All five logical Dice | 72.84 / 72.82 | 73.32 / 73.30 |
| All five mean logical Dice | 53.32 / 53.21 | 54.42 / 54.30 |
| All five structural Dice | 28.26 / 30.84 | 28.26 / 30.84 |
| All five combined Dice | 69.25 / 69.48 | 69.74 / 69.96 |
| Logical misses | 128 / 128 | 117 / 117 |
| Good photos flagged | 19 / 22 | 19 / 22 |

The same two-network ensemble was used with both earlier detector starts. The 11 newly overlapping bottle predictions include eight of the last 22 logical examples. The other three overlap smaller defects, where the broad outline is imprecise. No good or physically defective predictions changed. The main inspector stays unchanged.

Run `python -m normal_parts.site_hide_check` with the five product directories and then `python -m normal_parts.site_hide_results`. The latter combines measured outlines with archived earlier predictions. The live `site_hide.inspect` wrapper fits the two visible classifiers and runs the conservative check from normal references.

A separate live refit checked all 330 bottle test photos against the first incoming detector start. Nonempty incoming masks were represented by occupied placeholders and checked for preservation. All 11 additions matched the archived areas and intersections, and all other blank predictions stayed blank.
