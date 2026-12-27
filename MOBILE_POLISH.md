# Following the edge of an unfamiliar object

A coarse warning can cover an entire object and still include a lot of empty space. For example, drawing a tight convex border around an hourglass fills in the gaps on both sides. A colour-based foreground estimate can remove these gaps, but can also cut away dark parts of the object.

## What the network learns

On normal photographs we find groups of bright or textured pixels and close small gaps. These rough outlines are automatically generated training labels. We enlarge, shrink, shift or fill the outlines and ask a small convolutional network to recover the original from brightness, local detail and the corrupted mask. Training uses 650 batches of 16 crops per seed. An earlier experiment pasting artificial cutouts produced too many false edges and was discarded.

At inference, we average the network's scores over four rotations. GrabCut independently estimates a foreground using the original warning, with a central seed based on the distance to the edge. For padded and convex outlines, if more than a tenth of the colour prediction falls outside the warning, we instead trim only pixels with low network scores. Coarse stride-four predictions can expand. When less than two thirds of the original warning survives and the network expects a larger area than the retained intersection, we keep the original warning.

## Screw-bag structural Dice

| Method | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous outline | 84.03% | 83.01% |
| Neural prediction alone | 82.87% | 82.15% |
| Colour alone | 84.07% | 83.10% |
| Colour with area checks alone | 84.77% | 83.78% |
| Also trim spill with the network | 84.81% | 83.84% |
| Also use neural area to check shrinkage | **84.96%** | **83.95%** |
| Additionally restore high-confidence neural pixels | 84.95% | 83.91% |

Most of the gain comes from the guarded colour estimate. The neural checks add 0.19 and 0.17 percentage points over the area checks alone. Mean Dice per damaged bag rose from 69.82% and 68.66% to 70.35% and 69.17%. Complete misses stayed at 10 and 11 of 82. The method can only refine an existing warning.

The replay examines all five archived collections. Only screw bags have the required mobile inventory. Of 11 eligible proposals in each run, seven and six changed respectively. Logical cases, good photos and the other four products were unchanged. Two separately trained sets of models produced identical candidate count files at each seed.

For live inference pass the original warning and its source to `predict`. The archive lacks source tags, so the replay traces changes in predicted area at the residual hull, medium copy and broad padded fragment stages. It checks regenerated area and overlap counts against the previous record before reporting results. Equal counts cannot establish pixel identity. The selection rules and thresholds were developed with benchmark feedback. Blind generalization remains untested.

## Reproduce

Run from the repository root in the vision environment. The first command after export replays saved counts. The loop refits the mobile models from normal images.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.mobile_polish_results
for seed in 42 7; do
    python -m normal_parts.mobile_polish_check .artifacts/cross/screw_bag /tmp/polish "$seed"
done
python -m normal_parts.mobile_polish_results /tmp/polish
python -m unittest tests.test_mobile_polish
```
