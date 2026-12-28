# Finding material left outside the expected footprint

The [occupancy predictor](SITE_REGION_OCCUPANCY.md) originally narrowed existing whole-region warnings. Some small pieces of unexpected material received no warning at all. On healthy photos, a small center error can expose a long, thin strip along the side of a normal item. An area test can mistake the strip for a separate object.

We now test empty predictions when the landmark count matches the learned count. We compare two measurements on the same unexpected pixels. The first uses the largest connected area. The second uses the largest distance to the patch boundary, an estimate of how large a disk fits inside it. Each must exceed 1.5 times its maximum on 62 healthy validation boxes. We return only the component containing the peak. The multiplier and choice of check were informed by retrospective test results.

| Seed | Method | Structural Dice | Mean per damaged photo | No overlap | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | [Incoming](SITE_REGION_SPREAD.md) | 86.924% | 32.332% | 52/90 | 86.996% |
| 42 | Area | 87.374% | 34.187% | 50/90 | 87.099% |
| 42 | Depth | 87.499% | 35.140% | 49/90 | 87.127% |
| 7 | Incoming | 86.185% | 30.874% | 54/90 | 84.586% |
| 7 | Area | 86.403% | 31.811% | 53/90 | 84.637% |
| 7 | Depth | 86.533% | 32.774% | 52/90 | 84.668% |

Both variants matched the prototype masks on all 275 photos at both seeds. Both methods recovered photo 010 and, in the first run, 016. Using depth recovered 008 in both runs. It covered 3,367 and 3,354 of 4,011 annotated pixels on that photo. No healthy or logical predictions changed. The new check still misses more than half of all damaged boxes.

Replace `--occupancy learned` in the [spread command](SITE_REGION_SPREAD.md#reproduction) with `--occupancy learned-depth` or `--occupancy learned-area`. Run `python -m unittest tests.test_site_region_occupancy` to check the patch selection and count requirement.

## Fresh verification

We refit the shared inventory pipeline from the original photos in separate processes for seeds 42 and 7, with all options in the [five-product comparison](SITE_INVENTORY_TOTALS.md#reproduction). Both runs reproduced the depth rows, including the healthy alarms, missed defects and all pixel totals. The 1,447,627 annotated structural pixels overlapped 1,182,454 and 1,162,444 predicted pixels out of 1,255,158 and 1,239,090 respectively. The same 275 photos were used for both runs.
