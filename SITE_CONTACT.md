# Is the wire actually connected?

A loose wire can end close enough to the correct opening to look connected. In healthy examples, a small area inside the housing looks different when the wire is present. We use that difference to check the connection.

The earlier geometry check locates two supports and estimates repeated positions. On each side, the position nearest the visible wire tip supplies a likely occupied example. The other positions supply examples of empty openings. Averaging the color differences over healthy photos reveals a 290-pixel window. A small neural classifier learns to distinguish occupied and empty windows from color measurements. It tries 25 nearby alignments before raising a warning below both zero and the lowest healthy validation score on that side.

## What changed on 85 damaged connectors?

Each pair shows seeds 42 and 7. The replay reused earlier predictions and evaluated the new check where the earlier mask was empty.

| Check | Pooled structural Dice (%) | Mean per photo (%) |
|---|---:|---:|
| Previous | 87.54 / 86.86 | 64.35 / 65.06 |
| Window alone | 87.53 / 86.82 | 66.40 / 66.03 |
| Include distance to visible wire | 87.62 / 86.87 | 67.45 / 66.64 |
| Also reject unusually tilted supports | 87.69 / 86.95 | 67.45 / 66.64 |

The first run recovered photos 024, 026, 028 and 032. The second recovered 024 and 032. It already marked part of the damage in 026 and 028. Rejecting angles outside the healthy range avoided 452 misplaced pixels on 037, which remains missed. No logical or healthy predictions changed.

The window location is learned. The geometry assumptions, nearest-tip rule and outline construction are engineered. This check leaves existing outlines alone, including incomplete ones. Test errors informed development, so the results need independent validation.

## Reproduce

Run the following from the repository root with the five dataset paths set. The full command refits earlier stages too.

```sh
python -m unittest tests.test_site_contact
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --contact
```
