# Which combinations of color and texture look unusual inside an item?

After [checking reflections between items](SITE_GAP_REFLECTION.md), most remaining breakfast box misses involved small areas on the fruit. The largest local texture response alone did poorly. Healthy stems and the transition from fruit to tray can both produce strong contrast. A denoising autoencoder also put strong responses outside the annotated defects on photos 071 and 074 at seed 42.

## Learning from healthy items

The [density experiment](normal_parts/site_item_density.py) takes every third healthy training photo, 117 boxes in total. The existing detector supplies item positions and an estimated radius. We take three candidate crops per box, leaving out the spare detection. On a grid with five-pixel spacing in the normalized crop, we measure brightness, red minus green and green minus blue. For each channel we measure the local mean, the difference from a broader mean and four local texture statistics. These describe variation at different scales.

We compare two estimates of how unusual a patch is.

* The memory finds three similar healthy patches in the standardized 18-dimensional measurements. It uses the root mean square distance from an approximate nearest-neighbor search.
* A normalizing flow learns the joint distribution of these measurements. Six neural layers transform healthy measurements toward a standard Gaussian. Each layer uses half the variables to predict a shift and scale for the others after a fixed random permutation. We train for 1,200 batches with small Gaussian noise. The score is negative log likelihood up to a constant. No real damage examples or artificial defect masks are used in this step.

We average each score across three by three grid points. Only detected items above the upstream confidence threshold can trigger a warning. We restrict the search to the inner 40 pixels of a normalized radius of 64 because edges produced large responses in early tests. This choice can miss genuine damage near an edge.

## Combining the two estimates

Each score is divided by its own highest healthy validation response. At each location we keep the smaller normalized score. That value must exceed the highest such agreement across 62 healthy validation boxes. We compare two outlines at the same winning location. The first uses the joint score. The second uses the memory distance. In each case we keep the connected region above half the response at that location and map it back to the original photo. Only empty predictions are eligible.

## Breakfast box results

Pairs show seeds 42 and 7. Means give equal weight to all 90 damaged boxes. Healthy alarms are counted on 102 test photos.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 86.520 / 85.493 | 51.820 / 50.403 | 18 / 20 | 0 / 0 |
| Memory only | 86.575 / 85.493 | 53.280 / 50.403 | 16 / 20 | 0 / 0 |
| Flow only | 86.545 / 85.517 | 52.884 / 51.309 | 16 / 18 | 1 / 0 |
| Agreement, joint outline | 86.561 / 85.542 | 53.010 / 51.714 | 16 / 18 | 0 / 0 |
| Agreement, memory outline | 86.575 / 85.546 | 53.280 / 51.869 | 16 / 18 | 0 / 0 |

The flow alone flagged a healthy photo at seed 42. The memory alone missed both recoveries at seed 7. Taking the weaker score at the same location and calibrating that agreement recovered photos 057 and 058 in both runs without an additional healthy alarm. The memory outline reached 63.85 / 63.20% Dice on 057 and 67.56 / 68.76% on 058. These four comparisons informed our choice of outline.

## Verification and limits

We reused upstream predictions and the learned assortment detectors. Only breakfast boxes supplied an eligible model. We refitted the flow and memory from disk, then compared the changed pixel counts with a separate fit using in-memory crops and a larger search grid before restricting the peaks. Predicted areas and overlaps agreed for both seeds and all variants. We checked order, truth areas and overlap bounds across 1,568 photos per run. All 15 pooled targets still passed.

The radius and outline choices used feedback from benchmark failures. Two recoveries on the same photos across two training starts give limited evidence. Transfer to other products is untested and 16 and 18 of 90 damaged boxes remain complete misses.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --item-density
python -m unittest discover -s tests -p test_site_item_density.py
```
