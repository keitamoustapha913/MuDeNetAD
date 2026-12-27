# Can one network find scratches across five products?

Breakfast boxes and connectors account for most of the physical defects missed by the [standalone detector](FIVE_PRODUCT_PROGRESS.md#what-does-the-newer-inspector-miss). The local blemish model could only train on smooth regions inside detected compartments. Here we remove that requirement. A single convolutional network sees examples from all five collections. It receives no product names, component masks or coordinates.

## What the network sees

For each collection, sample 64 good training photos without replacement and draw 24 random 64 × 64 crops per photo. The resulting 7,680 crops mix all five products. Each batch contains four clean examples and twelve artificial changes. The model sees colour and differences from local averages at two scales. We recompute these differences after changing the image so that training and inspection use the same inputs.

Compare two training tasks with identical crop samples per seed. The first draws long strokes of varying contrast. The second draws shorter marks with a radius of 3 to 13 pixels along one axis and 1 to 3 along the other. The second task also changes opacity and colour sampling, so this comparison cannot isolate length alone. Both models learn for 900 batches per seed.

## How to read the experiment

At inspection time we group adjacent pixels with positive network scores and keep the region with the largest sum. For each collection the strongest such response on normal validation images sets the cutoff. The learned weights are shared across products. Calibration still uses a separate set of good images for each product.

We only fill empty predictions. This preserves existing outlines but cannot correct a warning in the wrong place. Three rules compare the sum alone, the sum with a mean score above log(5), and the sum with an image peak above its normal validation maximum. The peak can come from another region. The scores are not probabilities.

The coverage diagnostic asks what would happen if we accepted the highest scoring region on every empty prediction. It uses test masks only for measurement. If the proposed region misses the damage, changing the cutoff can never fix that image. A proposal that touches a single marked pixel counts as overlap, so we also report Dice.
