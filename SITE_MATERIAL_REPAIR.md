# Narrowing material warnings with healthy examples

In the [previous experiment](SITE_FRAGMENT_VOTE.md), the first run highlighted 91,072 pixels on breakfast box 021. Only 499 pixels were damaged. The detector correctly identified the affected compartment but offered little help finding the damage inside it.

## What the network learns

Each discovered material region supplies healthy examples of six patch measurements, three color averages and three levels of texture. We center and whiten these measurements using the training images, add Gaussian noise and train a small network to predict the original values. A patch the network cannot reconstruct is a candidate for damage. A separate control measures distance from the healthy mean in the same coordinates.

For each measure we subtract the 95th percentile of healthy validation scores at each position, keeping only positive differences. We average these differences over five by five patch locations and divide by the strongest validation response for that region. The joint method takes the larger of the two resulting scores at each site.

We require a peak above 1.5 times the validation maximum. The outline includes scores above both 0.45 and 18% of the current peak. A response covering over 30% of the region may represent a widespread substitution, so we leave it alone. We only add a finding to an empty prediction or replace a mask matching one entire learned region. These choices are hand-designed. The network receives no product names or supplied compartment boundaries.

## Why preserve existing partial outlines?

An earlier rule allowed replacement when a warning covered 80% of a region. On damaged photo 085 in the second run it reduced correct overlap from 32,768 pixels to 11,242. Requiring an exact match preserved this outline. On photo 021 the first run now highlights 2,803 pixels and retains all 499 damaged pixels. Some narrowed predictions still lose true damage. On photo 070 in the second run, overlap fell from 10,239 pixels to 2,310.

Development included inspection of benchmark failures and adjustment of thresholds. These are retrospective measurements. Only the regional inventory branch qualified for the new check, so the results do not establish transfer to other products.

## Breakfast box results

Pairs give seeds 42 and 7. The neural reconstruction improves on the distance control in both runs. The joint method recovers six additional damaged photos in each run, leaving 48 of 90 completely missed.

| Method | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 44.358 / 38.729% | 17.393 / 15.675% | 74.743 / 70.639% |
| Distance | 49.624 / 41.389% | 22.937 / 20.512% | 76.933 / 71.950% |
| Neural reconstruction | 54.763 / 46.168% | 25.471 / 23.379% | 78.766 / 74.249% |
| Joint | 56.023 / 46.292% | 27.038 / 24.235% | 79.169 / 74.273% |

Extra pixels on damaged boxes fell from 1,199,244 / 1,600,989 to 514,797 / 969,369. Missed damage pixels fell from 693,271 to 684,026 in the first run but rose from 715,496 to 719,703 in the second. All 102 healthy and 83 logical photo count records stayed unchanged.

## Five-product experimental replay

| Pooled Dice | Previous | Joint |
|---|---:|---:|
| Logical | 87.001 / 87.616% | 87.001 / 87.616% |
| Structural | 49.280 / 45.241% | 56.996 / 50.801% |
| Combined | 82.802 / 82.961% | 84.055 / 84.061% |

The experimental detector still missed 236 / 227 of 432 damaged photos. We refit the patch models on original healthy images using cached upstream discoveries and transfer decisions. We reused the other four products' records, checked annotation areas and classes across all 1,568 photos per seed and independently aggregated the results. The stronger hybrid benchmark is unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --repair
python -m unittest discover -s tests -p 'test_site_material_repair.py'
```
