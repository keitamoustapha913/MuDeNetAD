# Where could a missing part have been?

The [previous detector](SHARED_EXTRAS.md) used the outermost observed part centers to estimate where a part could occur. A center rarely reaches the edge of a container. The resulting search area covered 105,408 pixels on screw bags. The earlier inventory checks could identify the right problem and still leave a substantial portion of the annotation uncovered.

## Finding a boundary from healthy photos

1. Compute the median of 96 healthy training photos. Moving parts tend to disappear and stationary edges remain.
2. Collect part centers from the neural detector using healthy training and validation photos.
3. At each pixel measure the brightness range in a three by three neighborhood. Start with the smallest range and admit successively stronger changes until all centers belong to one connected region.
4. If that region reaches the image frame, keep the previous prediction. Otherwise expand the region by one pixel to account for the width of the neighborhood.

No coordinates, container shape or product name enter this procedure. The local contrast measurement and connectivity rule are engineered. It assumes that the parts share one enclosed region with a visible boundary. One false center outside that boundary can prevent discovery.

Only missing and substituted part alarms use the new region. The surplus silhouettes and the underlying alarm decisions stay unchanged. A missing part has no observable location, so this is a search region.

## Comparisons

We compare the earlier center estimate, marking the whole frame, a small convolutional network and the directly discovered region. The network learns to predict the discovered region from individual healthy photos with a pixel classification loss. Every image has the same training target. This checks whether learning a mask from individual appearances improves on the stationary estimate. It is not independent supervision.

## Results on screw bags

Pairs give seeds 42 and 7. Both sets of learned centers selected the same 9,546 pixels on the reduced grid, covering 152,736 original pixels. Rotating the median image and detected centers by a quarter turn produced exactly the rotated mask. This tests the boundary step only.

| Search region | Pooled logical Dice | Mean logical Dice per photo | Pooled combined Dice |
|---|---:|---:|---:|
| Previous center estimate | 62.663 / 61.616% | 27.019 / 27.032% | 58.422 / 58.472% |
| Entire frame | 58.641 / 58.039% | 24.293 / 24.399% | 56.102 / 56.143% |
| Network | 75.960 / 74.183% | 30.550 / 30.241% | 71.480 / 70.887% |
| Discovered region | 79.219 / 78.002% | 31.744 / 31.612% | 74.360 / 74.380% |

We retained the directly discovered region. The network improved on the previous estimate but scored lower than the region used for its training labels. Marking the whole image made performance worse. All comparisons overlapped 49 of 137 logical defects and flagged one of 122 healthy photos. Structural Dice stayed at 9.674 / 10.328%.

The large pooled improvement comes from outlining already detected cases more accurately. Both runs still completely missed 88 logical defects and fell short of the 80% pooled logical target. Only screw bags qualified. The other four products carry forward their previous scores. This is a retrospective experiment with normal target adaptation. We inspected test errors during development.

## Reproduction

Run from the repository root. Replace verify with write to generate the archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_enclosure_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_enclosure
```

Rows give seed, product, method, expected count, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Recomputed rows append mean logical and structural Dice per defective photo. Prior pooled scores and hit counts must match the surplus archive.
