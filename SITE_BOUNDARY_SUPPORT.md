# Keeping tear outlines near visible openings

The [endpoint review](SITE_TIP_CONTEXT.md) left long narrow warnings along some bag edges. A tiny error in the estimated edge can make the background appear to extend into the bag.

The [optional review](normal_parts/site_boundary_support.py) repeats the fitted opening check on nonempty predictions. It requires the opening to exceed the healthy calibration limit and the reconstructed rough outline to have the same area as the incoming prediction. Equal areas do not guarantee identical masks. The evaluation pipeline stores counts, so a different warning of exactly the same size could be mistaken for an opening.

We keep predictions at least eight pixels inside the estimated boundary. Closer to the edge, a prediction needs nearby evidence that the exterior is visible inside. We reuse the opening classifier's score above two and its five-pixel closing operation. We allow ten pixels along each axis for the eight-pixel detection depth and two-pixel expansion, using the diagonal as a distance limit. All nearby openings can provide evidence. The shallower check helps retain narrow sections.

## Screw bag results

Pairs show seeds 42 and 7. Both use the same 82 damaged bags.

| Minimum depth for supporting evidence | Pooled structural Dice (%) | Mean structural Dice (%) |
|---|---:|---:|
| Incoming | 84.905 / 84.935 | 78.663 / 78.578 |
| Eight pixels | 85.123 / 85.143 | 78.748 / 78.659 |
| Four pixels | 85.227 / 85.256 | 78.878 / 78.793 |

The four-pixel setting improved five and four outlines and worsened two in each run. One damaged bag remained completely missed. Logical predictions and healthy alarms were unchanged. Removing one influential photo can lower pooled structural Dice to 84.226% and 84.249%. The pass is fragile.

## Verification

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --boundary-support
```

This comparison reused earlier predictions and refitted the opening models for screw bags. The other four products passed through unchanged. We checked photo order, classes, annotated areas and overlap bounds for all three settings across 1,568 photos per seed. The depth and distance choices were explored using development results. This is a hand-designed correction on a familiar benchmark. A blind evaluation remains necessary.
