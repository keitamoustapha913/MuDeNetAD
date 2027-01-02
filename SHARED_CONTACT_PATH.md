# Learning where a wire should connect

A wire can look perfectly healthy and still enter the wrong opening. The previous inspector often marked a small part of that wire. It scored over 87% pooled logical Dice, yet averaged under 68% when every logical connector photo had an equal vote. Connectors were the last of the five products below 80% on that second measure.

## How the check works

1. Look for two bright supports with a visible strip of material between them. The [attachment model](SHARED_ATTACHMENT.md) learns which positions on opposite sides normally go together. Only the connector collection qualified in these runs. Product names play no role in this decision.
2. Use the wire color as a clue. Align the supports across good photos and find the area that changes color along with the wire. This estimates the opening without drawing a box by hand.
3. Predict how the opposite support should fit and where the wire should travel. When the two ends disagree, highlight the affected path and openings. Check for an extra wire by looking for two separate strips across most of the gap.
4. Look for breaks close to an opening. We weakened short stretches of the color signal in healthy examples and trained a small network to locate them. We set the alarm threshold using healthy examples. This check runs only when earlier checks left the photo blank.

The position and extra-wire checks preserve existing warnings mainly outside the gap. A separate size check handles large differences between the two supports. These safeguards matter because the housing itself can be damaged.

## What changed

Each pair gives seeds 42 and 7 on the same 312 connector photos. A hit means at least one correct pixel.

| Measure | Previous | With contact checks |
|---|---:|---:|
| Mean logical Dice per photo | 67.784 / 67.666% | 82.682 / 82.679% |
| Logical hits out of 108 | 103 / 102 | 108 / 108 |
| Mean structural Dice per photo | 54.193 / 52.684% | 59.571 / 58.076% |
| Physical hits out of 85 | 56 / 55 | 65 / 64 |
| False alarms out of 119 | 0 / 0 | 0 / 0 |
| Pooled logical Dice | 87.385 / 87.378% | 92.495 / 92.504% |
| Pooled structural Dice | 86.337 / 86.305% | 86.527 / 86.500% |
| Pooled combined Dice | 87.327 / 87.319% | 92.176 / 92.183% |

## Which changes mattered?

- Applying the path prediction without safeguards overwrote housing warnings and reduced pooled structural Dice to 77.487 / 77.416%.
- With safeguards, direct distance and neural path predictions tied at 78.037 / 77.898% mean logical Dice. Including the openings raised this to 78.319 / 78.183%.
- Used alone, direct size measurements narrowly beat the learned partner estimate, scoring 70.991 / 70.872% versus 70.961 / 70.844% mean logical Dice. The joint experiment uses the learned estimate. These comparisons do not establish an advantage for neural geometry prediction.
- A simple color check and the network trained on simulated breaks each recovered nine damaged photos. The simple check also flagged one healthy example in each run. The network avoided that alarm.

The remaining 20 / 21 physical misses and imperfect outlines limit reliability. The system still uses manually designed geometry checks, thresholds and rules for combining predictions. Test failures influenced development. Both runs use the same benchmark, so blind evaluation is still needed.

## Reproduce the comparison

Run from the repository root with the five extracted dataset roots in the order shown.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_contact_path_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_contact_path_${seed}.txt" -
done
```

The check uses the first 96 sorted training photos per collection and healthy validation photos. For connectors it refits the previous inspector, checks its baseline against the archived report and evaluates all variants. The other four products retain the [previous study](SHARED_REPEAT_POSE.md) scores after healthy eligibility checks.

The [seed 42](shared_contact_path_42.txt) and [seed 7](shared_contact_path_7.txt) reports list seed, product, variant, pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice and healthy alarms. Recomputed rows append mean structural Dice, physical warnings with zero overlap and mean logical Dice. The final variant is named `joint`.
