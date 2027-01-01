# Learning missing packaging from healthy outlines

The [appearance review](CONTEXT_LIGHT.md) left 53 of 82 physically damaged screw bags without correct overlap. Several misses showed the same dark surface visible outside the bag. The [earlier opening detector](SITE_OPENING.md) fits a rectangle and refines each of its four sides. We tested whether a network could infer the missing region without receiving a rectangular model.

## Training exercise

Use every sixth healthy training image, already resized to long side 640. At quarter resolution we separate brighter and darker regions in the median photograph by Otsu thresholding. We look for stable dark regions connected to the image boundary with a standard deviation below two intensity levels. We require at least 5% coverage for each of the stable exterior and brighter interior and a gap between the 99.9th percentile outside and first percentile inside. That supplies an appearance threshold for a binary silhouette. The detector abstains if these checks fail.

A convolutional network learns to restore artificial cuts in random crops of healthy silhouettes. Three quarters of the crops receive an ellipse at a random angle, position and size. Only erased foreground pixels are targets. The other crops remain intact. This is the [scale network](context_zoom.py) architecture trained from scratch on a different task. Neither component coordinates nor product names enter the model. The contrast assumptions, synthetic cuts and score selection remain engineered.

The detector keeps the strongest connected region of missing material by summed positive logits. It must exceed the largest such score on all healthy validation photos. A separate experiment averages the logits of eight rotated and reflected views after reversing each transformation. Each alternative has its own validation cutoff. We compare these with a fixed median silhouette and morphological closing with a 25-cell square.

## Additional warnings on screw bags

All comparisons below preserve earlier nonempty warnings. The two numbers in each cell are seeds 42 and 7. Structural overlap counts damaged photos with at least one correct pixel. Dice percentages are calculated on the existing benchmark grid. There are 122 healthy, 137 logically defective and 82 physically damaged test bags.

| Method | Overlap of 82 | Healthy alarms | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 29 / 29 | 0 / 0 | 41.31 / 44.46 | 21.80 / 23.14 | 83.62 / 83.69 |
| Median silhouette | 29 / 29 | 1 / 1 | 36.36 / 40.20 | 21.80 / 23.14 | 83.36 / 83.46 |
| Closing | 29 / 29 | 0 / 0 | 41.31 / 44.46 | 21.80 / 23.14 | 83.62 / 83.69 |
| Single view | 38 / 33 | 3 / 0 | 50.43 / 46.50 | 29.45 / 25.93 | 83.70 / 83.68 |
| Eight-view mean | 37 / 38 | 0 / 0 | 48.41 / 50.45 | 28.39 / 29.63 | 83.71 / 83.76 |
| Mean plus 2 pixels | 37 / 38 | 0 / 0 | 50.16 / 52.32 | 29.52 / 30.98 | 83.73 / 83.79 |
| Mean plus 4 pixels | 37 / 38 | 0 / 0 | 51.07 / 53.39 | 29.90 / 31.52 | 83.74 / 83.80 |
| Mean plus 8 pixels | 37 / 38 | 0 / 0 | 51.22 / 53.63 | 29.45 / 31.13 | 83.73 / 83.79 |

The eight-view mean preserved all logical and healthy predictions. Logical Dice stayed at 84.327% and 84.347%. It missed one damaged photo found by the single view at seed 42. We compared expanding the new warnings because several covered only the centers of tears. The four-pixel expansion is one model cell and gave the highest average per damaged photo of the tested radii. For example, on 002 at seed 42 this raised correct pixels from 1,488 to 2,140 out of 2,539, with 162 new false pixels. This is a retrospective choice based on the same test photos. It does not establish that the same expansion will help other products.

## Transfer check

The same training and inference procedure ran independently on each collection. Standalone eight-view predictions before expansion touched 8 / 10 damaged bags with no healthy alarms. Only 8 / 9 were new because an earlier warning already covered one seed 7 case. On bottles the network touched zero physically damaged photos and flagged 1 / 2 healthy photos. On boxes it touched 2 / 1 damaged photos and flagged 3 / 1 healthy photos. Pushpins and connectors failed the contrast check and received no model. Contrast alone is insufficient to decide when this module will help. The [full hybrid evaluation](SURFACE_JOINT.md) remains unchanged.

## Reproduction

Use the vision environment. Records give the exterior threshold and, for each fit, the healthy limits and sparse per-photo counts of annotated, correctly marked and predicted pixels. A null record means abstention. The border check refits each network and verifies the calibration values and all new base masks by pixel counts before expansion. The report checks annotation counts for proposed changes against the prior archives. The repeated eight-view screw-bag run reproduced the archived file byte for byte.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bag=.artifacts/cross/screw_bag
bottle=~/Downloads/juice_bottle
box=.artifacts/cross/breakfast_box
pins=.artifacts/five/pushpins
connectors=.artifacts/five/splicing_connectors
python -B -m context_gap_check "$bag" | cmp - context_gap_bags.txt
python -B -m context_gap_check "$bottle" "$box" "$pins" "$connectors" | cmp - context_gap_others.txt
python -B -m context_gap_check --vote "$bag" | cmp - context_gap_vote_bags.txt
python -B -m context_gap_check --vote "$bottle" "$pins" | cmp - context_gap_vote_juice.txt
python -B -m context_gap_check --vote "$box" "$connectors" | cmp - context_gap_vote_box.txt
for s in 42 7
do
    python -B -m context_gap_border "$bag" "$s" | cmp - "context_gap_border_$s.txt"
done
python -B -m context_gap_report
python -B -m unittest tests.test_context_gap
```

For inference, call VoteReview.learn with healthy training images, validation images and a seed. When a model is available, refine(image, prior, radius=4) applies the four-pixel expansion only to new warnings. The default radius is zero.
