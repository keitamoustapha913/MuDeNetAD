# How much room does a moving label need?

A good label can move slightly between photographs. A tight crop cuts off the edges. A wide crop sometimes includes the liquid above the label, so the model can mistake a normal change of juice color for damage.

The [registered parts experiment](normal_parts/site_registered_parts.py) aligns good products and learns how far the edges of each recurring component usually travel. It estimates that range separately for each appearance group and keeps the area shared by all groups. This lets the model compare a label with examples of the same label in its own coordinate system.

## What was learned

The optional stage checks for recurring components and for positions where differences between appearance groups exceed variation within groups. Only juice bottles qualified at both seeds. The 335 normal bottles split into groups of 112, 111 and 112, up to ordering. Connectors also had three groups, but lacked consistent spatial differences on this grid.

After alignment the model maps component measurements from the 128 × 128 grid to the original photograph. For each group it uses the first percentile for left and top edges and the 99th for right and bottom edges. Each group needs at least eight complete examples. The two shared regions at both seeds were (99, 278, 125, 129) and (100, 480, 120, 69) in x, y, width, height order. These are outputs of the experiment.

The detector reuses ContextNet to predict appearance from other components and PixelNet to recognize synthetic alterations. It calibrates on 54 healthy validation bottles. A final check for unusual variation across the image can fill an empty prediction. Invalid geometry or unstable foreground leaves the incoming result unchanged. The selection criteria, percentiles and checks are engineered choices.

## Bottle comparisons

Scores are pooled Dice percentages on 330 test photos, including 94 good bottles. Pairs give seeds 42 and 7. The two exploratory crop comparisons used seed 42 only.

| Approach | Logical | Structural | Combined |
|---|---:|---:|---:|
| Incoming learned layout | 85.262 / 85.173 | 56.119 / 58.522 | 80.496 / 80.727 |
| Tight median boxes | 79.801 | 83.185 | 80.310 |
| One travel range across all appearances | 70.197 | 43.133 | 66.860 |
| Shared area across appearance groups | 87.924 / 87.867 | 87.348 / 86.881 | 87.860 / 87.757 |
| With final variation check | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |

The last check recovered one logical case at each seed. The full model overlapped all 142 logical defects and 93 of 94 damaged bottles. Mean structural Dice per damaged bottle rose from 30.906 / 32.896% to 74.399 / 73.815%. False alarms increased from 3 / 2 to 5 / 6 of 94 good bottles. Even one correctly highlighted pixel counts as overlap.

## Reproduction

Run from the repository root with the vision environment active.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --registered-parts \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{splicing_connectors,pushpins}
```

The [five-product comparison](FIVE_PRODUCT_PROGRESS.md#latest-experimental-results-with-learned-layouts) reuses the previous counts for the four collections where the new stage did not activate. Both seeds use the same test images. Benchmark feedback informed development, so an independent test is still needed.
