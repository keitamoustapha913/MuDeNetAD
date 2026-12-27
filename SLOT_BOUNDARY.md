# Where did the broken part point?

On damaged tray 015 the [previous detector](SLOT_PROFILE.md) outlined 712 pixels and overlapped only 51 of the 473 marked pixels. The remaining piece was wider across the pin than along it. A nearby tray divider made the direction ambiguous, so the reconstructed body extended into a neighbouring slot.

## Learning the original position

From every second good training image, align each component with the normal template. Cut the foreground mask at three distances and measure the surviving end. Randomly perturb its direction. This produces 8,369 examples per run with known offsets back to the original centre and direction. A small convolutional network learns these offsets from a local colour crop of the original normal image. Only the measurement mask is cut, so the training crops can still show intact surroundings.

For a short transverse fragment, try both directions and prefer the reconstruction that claims fewer pixels outside its learned slot. Keep the earlier direction in a tie. For longer fragments, restrict only the projected thin extension to its own slot. Restricting the entire body on tray 018 would have reduced overlap from 196 pixels to 17. Restricting the extension preserved all 196 and removed 206 false pixels.

These checks use the previously discovered positions and normal dimensions. The fragment selection, two-direction search and boundary rules are hand-designed. The live predictor replaces only an exact match to the earlier body mask. The saved replay verifies the previous area and overlap counts, which cannot establish pixel identity on their own.

## Results

Pairs show seeds 42 and 7 on the same pushpin photographs.

| Method | Structural Dice | Mean Dice per damaged photo |
|---|---:|---:|
| Previous | 81.79% / 80.91% | 76.56% / 74.56% |
| Limit long extensions | 82.04% / 81.15% | 76.74% / 74.74% |
| Also try both directions with mean offsets | 83.25% / 82.36% | 77.56% / 75.57% |
| Use neural offsets | 83.32% / 82.45% | 77.62% / 75.66% |

Both runs improved Dice on trays 000, 002, 007, 015, 017 and 018 relative to the previous detector. On 015 the neural model covered 319 and 323 marked pixels. The mean-offset control covered 277 and 279. The simpler control did better on several other trays, and most of the overall gain came from resolving direction and constraining the extension. One physical miss remains in each run. Benchmark failures guided development. Independent evaluation is still needed.

## Reproduction

The first command replays all five collections. Only pushpins qualified for the earlier recurring component model. Fresh training and repeating the fragment training with the cached normal component model gave byte-identical candidate archives at each seed. The other four collections retain their earlier predictions.

```sh
python -m normal_parts.slot_boundary_results
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_boundary_check .artifacts/five/pushpins "$folder" "$seed"
done
python -m normal_parts.slot_boundary_results "$folder"
python -m unittest tests.test_slot_boundary tests.test_slot_profile tests.test_slot_repair tests.test_slot_pair tests.test_slot_surface tests.test_axis_completion
```
