# Can the inspector separate foreign material from an intact component?

The [error audit](CONTEXT_CHIP_LIVE.md) attributed over half the first pushpin fit's structural pixel errors to the cell inspection step. For example, on photo 047 the inspector covered 776 of 778 annotated pixels but also highlighted 1,040 unrelated pixels. On photo 050 it found only 586 of 1,380 pixels. A single change in outline width cannot solve both problems.

The earlier separator saw a binary silhouette. We tested whether keeping brightness and color contrast would help recover material on a dark background and separate nearby objects. This experiment changes both the representation and synthetic training task, so it cannot isolate the effect of either change.

## Learning on healthy cells

The [network](context_intrusion.py) sees two channels in a 32 by 32 crop from the automatically estimated grid. One channel measures average brightness and the other measures the spread between the strongest and weakest color channels. We cover part of the crop with a randomly oriented noisy rectangle. Its size depends on the foreground area of a second healthy cell and its intensity depends on that cell's peak values. The rectangle supplies pixel labels. Clean crops and superimposed healthy pairs receive empty masks to discourage marking every crowded cell.

For each photo we select the cell with the largest sum of squared predicted probabilities. It must exceed the strongest healthy validation cell. We also try averaging two models before selection and calibration. The [evaluation](context_intrusion_check.py) saves counts for thresholds of 0.25, 0.50 and 0.75. The [comparison](context_intrusion_audit.py) replays replacements only for the existing cell inspection step. This keeps empty decisions and the other inspection steps intact.

## Why replacing an outline is risky

The first single model at threshold 0.25 lowered logical Dice from 93.629% to 89.675% and lost correct overlap on four logical cases. A small local warning could overwrite a correct warning spanning multiple cells. Requiring a proposal between half and twice the area of the original retained all 91 logical overlaps in all four fits at that threshold. The area check was selected after examining errors.

| Primary seed | Initial structural Dice | Size check, one model | Size check, average of two | Physical photos reached before and after averaging |
|---|---:|---:|---:|---:|
| 42 | 73.265% | 71.436% | 73.283% | 71 → 71 |
| 7 | 73.350% | 74.684% | 75.045% | 73 → 73 |
| 13 | 70.983% | 73.830% | 71.423% | 69 → 67 |
| 29 | 70.810% | 68.854% | 69.442% | 68 → 66 |

The two pairs are 42 with 7 and 13 with 29. Each pair shares its averaged proposal across two different initial inspectors. Scores reuse the same 310 development photos. All six sets of proposals were generated independently of the recorded initial masks. The single model at seed 42 also exceeded the calibration limit on six healthy photos. Those warnings would be false alarms if used on their own. Replacing the existing outline remains an experimental comparison.

## Reproduction

Run in Bash with the vision environment active. Each comparison uses the [recorded initial decisions](CONTEXT_CHIP_LIVE.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
for seed in 42 7 13 29
do
    python -B -m context_intrusion_check "$root" "$seed" | cmp - "context_intrusion_$seed.txt" || exit 1
done
for pair in "42 7" "13 29"
do
    read -r first second <<< "$pair"
    python -B -m context_intrusion_check "$root" "$first" "$second" | cmp - "context_intrusion_pair_$first.txt" || exit 1
done
python -B -m context_intrusion_audit
python -B -m unittest tests.test_intrusion tests.test_chip_live tests.test_context_chip tests.test_complete_cells
```

## Keeping the original warning and checking agreement

We [refitted the complete inspector](context_intrusion_live.py) and trained two occlusion models per run. A proposal above 0.25 must pass the size check and overlap at least half the smaller mask. We then take the union of both outlines. These are engineering choices informed by the preceding experiments. The [audit](context_intrusion_live_audit.py) verified the original route and overlap counts against all 1,240 prior decisions and checked that extensions preserve previously correct pixels.

| Seeds | Initial structural Dice | Extend with one | Extend with pair | Initial → paired mean structural Dice per photo | Initial → paired combined Dice |
|---|---:|---:|---:|---:|---:|
| 42 and 7 | 73.265% | 74.654% | 73.993% | 65.265 → 65.539% | 93.327 → 93.332% |
| 7 and 42 | 73.350% | 72.926% | 73.712% | 66.194 → 66.306% | 93.314 → 93.315% |
| 13 and 29 | 70.983% | 72.125% | 71.132% | 62.759 → 62.753% | 93.298 → 93.295% |
| 29 and 13 | 70.810% | 70.810% | 71.549% | 62.205 → 62.438% | 93.300 → 93.307% |

Paired extension raised pooled structural Dice by 0.149 to 0.739 percentage points. No logical or healthy decisions changed. All 91 logical cases retained correct overlap and all 138 healthy cases remained clear. The numbers of physical cases reached remained 71, 73, 69 and 68 out of 81. These modest gains concern outlines only.

Photo 050 accounted for much of the gain. Paired extension added 280 to 318 correctly identified pixels and 29 to 55 extra pixels there. On photo 058 in the third fit it added 115 correct pixels and 515 extra pixels. This helps explain why mean structural and combined Dice fell slightly in that fit. The next question is whether local evidence can distinguish a reliable extension from an overextended outline within a cell. The 85% structural goal remains open for this separate inspector. The five-product hybrid benchmark is unchanged.

Reproduce the direct comparison after setting the environment and root above.

```bash
for pair in "42 7" "7 42" "13 29" "29 13"
do
    read -r first second <<< "$pair"
    python -B -m context_intrusion_live "$root" "$first" "$second" | cmp - "context_intrusion_live_$first.txt" || exit 1
done
python -B -m context_intrusion_live_audit
```
