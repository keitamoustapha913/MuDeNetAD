# Learning which warning shapes look like dents

The earlier inspector accepted some marks because their outlines were rounder than most warnings on healthy fruit. That rule kept box 055, where the texture network alone missed the damage. Could a network learn the same distinction from examples?

**The learned shape classifier replaced the axis-ratio rule in this stage.** It preserved the real box masks in both runs. It found nine and three additional simulated dents. The improvement is limited to artificial damage so far.

## How it works

The [cut detector](SHARED_CUT_TEXTURE.md) proposes marks. Each proposal looks like a small black-and-white silhouette. We crop the silhouette, pad its shorter side and resize it to 16 × 16 pixels. This removes its position and overall size while preserving proportions. The network gets no fruit name, location or measured axis ratio.

We generate dents with the [existing shading simulator](SHARED_RELIEF.md) and narrow cuts with the [cut simulator](SHARED_FISSURE.md). The classifier sees the outlines the detector actually produces. A synthetic proposal qualifies for training when more than a quarter of its pixels fall inside the simulated defect. Ordinary proposals on healthy images and proposals on simulated cuts form the comparison group.

| Training proposals | Seed 42 | Seed 7 |
|---|---:|---:|
| Ordinary warnings on healthy crops | 10 | 11 |
| Simulated narrow cuts | 264 | 265 |
| Simulated dents | 219 | 262 |

A network with 24 hidden units trains for 250 updates. Each batch contains 24 dent proposals and 24 comparison proposals. At inspection time we average its scores over four rotations. A positive score accepts a likely dent. The separate texture network can still accept a cut. Both depend on the upstream detector raising a warning first.

The detector and both classifiers use only healthy photos and artificial edits for training. The 62 healthy validation photos also supply ordinary warnings and calibration data. The simulators, overlap threshold, upstream warning checks and rule for combining the two classifiers remain hand-designed.

## Real boxes

All 275 predicted masks in each run matched the previous inspector. The new shape classifier retained 055 in both runs. The first run also kept 054. The texture and shape networks together retained 074 in both runs.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Damaged boxes reached out of 90 | 78 | 73 |
| Healthy alarms out of 102 | 1 | 3 |
| Mean structural Dice per damaged box | 64.599% | 60.525% |
| Pooled structural Dice | 88.554% | 88.085% |

Twelve and seventeen damaged boxes still have zero overlap. The outline on 055 still scores only 43.38% and 44.62%. Changing the acceptance rule cannot correct the boundaries of an accepted mark. Test failures informed the experiment, including the choice of training examples. These results are retrospective.

## Paired simulation on withheld crops

The other 255 healthy training photos supplied 763 crops excluded from fitting this stage. We applied one artificial cut and one artificial dent separately to each crop. Both methods received the same edits. A hit requires at least one correct pixel. Mean Dice includes zeros for misses.

| Edit | Method with texture network | Hits out of 763 | Mean Dice |
|---|---|---:|---:|
| Dent | Previous axis ratio | 504 / 620 | 46.474 / 56.745% |
| Dent | Learned silhouette | **513 / 623** | **47.260 / 56.982%** |
| Cut | Previous axis ratio | 645 / 670 | 63.869 / 66.601% |
| Cut | Learned silhouette | **646 / 670** | **63.956 / 66.601%** |

Each pair shows seeds 42 and 7. A paired replay found no lost detections or lower Dice on either simulation. Both methods flagged the same two clean crops per run. These edits use the same generator families as training. An independent test would need unfamiliar damage.

## Verification and reproduction

We reloaded the existing cut network weights, refit both classifiers and reused saved [pre-cut masks](SHARED_LANDMARK_FILTER.md). Only breakfast boxes qualified after checking all five collections. The other four scores were carried forward. We compared the new masks to the earlier inspector and separately replayed the decisions from saved response maps.

The [seed 42](shared_cut_silhouette_42.txt) and [seed 7](shared_cut_silhouette_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). The prior row precedes the cut stage. Sorted applies the cut detector alone. Texture and silhouette isolate each classifier. Joint accepts either. The [learned](shared_cut_silhouette_challenge.txt) and [reference](shared_cut_silhouette_reference.txt) simulation rows give seed, task, method, crop count, clean alarms, edited hits and mean Dice. The task named challenge uses cuts.

To retrain the cut network and regenerate eligible prior predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  for method in challenge reference; do
    flags=()
    report=shared_cut_silhouette
    if [[ $method == reference ]]; then
      flags=(--reference)
      report=shared_cut_texture
    fi
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
      -m normal_parts.shared_cut_silhouette_report "${flags[@]}" "$seed" \
      ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
      .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$method-$seed.log" \
      | diff -u "${report}_${seed}.txt" -
  done
done
for method in challenge reference; do
  grep -hE ' (challenge|dents) ' "$tmp/$method-"{42,7}.log \
    | diff -u "shared_cut_silhouette_${method}.txt" -
done
```
